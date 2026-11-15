"""Bounded buffer reuse, Arrow threads, pinned transfers, and epoch compatibility."""

from contextlib import closing
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from models.data import allocate_batch_buffers, create_data_loader, load_batch, prefetch_batches
from models.engine import run_epoch
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, SEQUENCE_LENGTH, WARMUP


class EchoTargets(torch.nn.Module):
    def forward(self, inputs, state=None):
        return inputs[..., :2], None


class DataLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / 'sequences.parquet'
        steps = np.arange(SEQUENCE_LENGTH)
        writer = None
        try:
            for group in range(3):
                values = (steps / SEQUENCE_LENGTH + group).astype(np.float32)
                columns = dict(seq_ix=np.full(SEQUENCE_LENGTH, group), step_in_seq=steps,
                               need_prediction=steps >= WARMUP, is_scored=steps % 2 == 0)
                columns.update({name: values for name in FEATURE_COLUMNS + list(TARGET_COLUMNS)})
                table = pa.table(columns)
                if writer is None:
                    writer = pq.ParquetWriter(cls.path, table.schema)
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_threads_preserve_order_masks_and_partial_batch(self):
        for workers in (0, 1, 3):
            with self.subTest(workers=workers):
                batches = [tuple(tensor.clone() for tensor in batch)
                           for batch in create_data_loader(self.path, [2, 0, 1], 2, True,
                                                           num_workers=workers)]
                self.assertEqual([len(x) for x, _, _ in batches], [2, 1])
                self.assertEqual([float(x[0, 0, 0]) for x, _, _ in batches], [2., 1.])
                self.assertEqual(float(batches[0][0][1, 0, 0]), 0.)
                expected = (np.arange(SEQUENCE_LENGTH) >= WARMUP) & (np.arange(SEQUENCE_LENGTH) % 2 == 0)
                np.testing.assert_array_equal(batches[0][2][0].numpy(), expected)
                torch.testing.assert_close(batches[0][0][..., :2], batches[0][1])

    def test_training_mask_and_rng_preserved(self):
        state = torch.get_rng_state().clone()
        with closing(create_data_loader(self.path, [0], 1, False)) as batches:
            _, _, mask = next(batches)
            np.testing.assert_array_equal(mask[0].numpy(), np.arange(SEQUENCE_LENGTH) >= WARMUP)
        torch.testing.assert_close(state, torch.get_rng_state())

    def test_only_two_allocations_are_reused_and_filled_in_place(self):
        groups = [2, 0, 1, 2, 1, 0, 2]
        pointers, sizes = [], []
        with patch('models.data.allocate_batch_buffers', wraps=allocate_batch_buffers) as allocate:
            for index, batch in enumerate(create_data_loader(self.path, groups, 2, True)):
                features, targets, masks = batch
                pointers.append(tuple(tensor.data_ptr() for tensor in batch))
                sizes.append(len(features))
                np.testing.assert_array_equal(features[:, 0, 0], groups[index * 2:index * 2 + 2])
                torch.testing.assert_close(features[..., :2], targets)
                self.assertEqual(masks.dtype, torch.bool)
            self.assertEqual(allocate.call_count, 2)
        self.assertEqual(sizes, [2, 2, 2, 1])
        self.assertEqual(pointers[0], pointers[2])
        self.assertEqual(pointers[1], pointers[3])
        self.assertNotEqual(pointers[0], pointers[1])

    def test_prefetch_stops_one_batch_ahead_until_consumer_advances(self):
        second_ready = Event()
        loaded = []

        def track_load(parquet, groups, *args, **kwargs):
            result = load_batch(parquet, groups, *args, **kwargs)
            loaded.append(groups[0])
            if len(loaded) == 2:
                second_ready.set()
            return result

        with patch('models.data.load_batch', side_effect=track_load), \
                closing(create_data_loader(self.path, [2, 0, 1], 1, False)) as batches:
            first = next(batches)
            self.assertTrue(second_ready.wait(timeout=5))
            self.assertEqual(loaded, [2, 0])
            self.assertEqual(first[0][0, 0, 0].item(), 2.)
            self.assertEqual(next(batches)[0][0, 0, 0].item(), 0.)
            self.assertEqual(next(batches)[0][0, 0, 0].item(), 1.)

    def test_arrow_thread_count_and_early_close_preserve_external_reader(self):
        original_threads = pa.cpu_count()
        with pq.ParquetFile(self.path) as parquet:
            for threads in (0, 1, 3):
                observed = []

                def track_load(*args, **kwargs):
                    observed.append((pa.cpu_count(), kwargs['use_threads']))
                    return load_batch(*args, **kwargs)

                with patch('models.data.load_batch', side_effect=track_load), \
                        closing(create_data_loader(parquet, [0, 1, 2], 1, False,
                                                   num_workers=threads)) as batches:
                    next(batches)
                self.assertTrue(observed)
                self.assertTrue(all(value == (threads or original_threads, threads > 0)
                                    for value in observed))
                self.assertEqual(pa.cpu_count(), original_threads)
                self.assertFalse(parquet.closed)

    def test_read_failure_propagates_and_closes_owned_reader(self):
        original_threads = pa.cpu_count()
        parquet = pq.ParquetFile(self.path)

        def fail_second_read(reader, groups, *args, **kwargs):
            if groups == [1]:
                raise ValueError('read failed')
            return load_batch(reader, groups, *args, **kwargs)

        with patch('models.data.pq.ParquetFile', return_value=parquet), \
                patch('models.data.load_batch', side_effect=fail_second_read), \
                closing(create_data_loader(self.path, [0, 1], 1, False,
                                           num_workers=2)) as batches:
            next(batches)
            with self.assertRaisesRegex(ValueError, 'read failed'):
                next(batches)
        self.assertTrue(parquet.closed)
        self.assertEqual(pa.cpu_count(), original_threads)

    def test_empty_and_single_batch_allocate_only_needed_storage(self):
        with patch('models.data.allocate_batch_buffers', wraps=allocate_batch_buffers) as allocate:
            self.assertEqual(list(create_data_loader(self.path, [], 256, False)), [])
            allocate.assert_not_called()
            with closing(create_data_loader(self.path, [0], 256, False)) as batches:
                self.assertEqual(next(batches)[0].shape[0], 1)
            allocate.assert_called_once_with(1, pin_memory=False)

    def test_numpy_prefetch_compatibility(self):
        with pq.ParquetFile(self.path) as parquet:
            for index, batch in enumerate(prefetch_batches(parquet, [2, 0, 1], 1, False)):
                self.assertTrue(all(isinstance(array, np.ndarray) for array in batch))
                self.assertEqual(batch[0][0, 0, 0], [2., 0., 1.][index])

    def test_epoch_closes_prefetch_when_consumer_raises(self):
        original_threads = pa.cpu_count()

        def fail_callback(*args):
            raise RuntimeError('consumer failed')

        with pq.ParquetFile(self.path) as parquet:
            with self.assertRaisesRegex(RuntimeError, 'consumer failed'):
                run_epoch(EchoTargets(), parquet, [0, 1, 2], batch_size=1,
                          chunk_size=1024, device='cpu', progress=False,
                          loader_workers=3, on_batch=fail_callback)
            self.assertEqual(pa.cpu_count(), original_threads)
            self.assertFalse(parquet.closed)

    def test_epoch_metrics_and_numpy_callbacks(self):
        seen = []

        def consume(groups, features, targets, masks, predictions):
            seen.extend(groups)
            self.assertTrue(all(isinstance(x, np.ndarray)
                                for x in (features, targets, masks, predictions)))
            np.testing.assert_array_equal(predictions, targets)

        with pq.ParquetFile(self.path) as parquet, \
                patch('models.data.pq.ParquetFile', side_effect=AssertionError('reader reopened')):
            result = run_epoch(EchoTargets(), parquet, [2, 0, 1], batch_size=2,
                               chunk_size=1024, device='cpu', progress=False,
                               data_path=self.path, loader_workers=1, on_batch=consume)
        self.assertEqual(seen, [2, 0, 1])
        self.assertEqual(result['mse'], 0.)
        self.assertAlmostEqual(result['weighted_pearson'], 1.)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for pinned transfer check')
    def test_cuda_pinned_transfer(self):
        copies, pointers = [], []
        with closing(create_data_loader(self.path, [2, 0, 1], 1, True,
                                        num_workers=2, pin_memory=True)) as batches:
            for batch in batches:
                self.assertTrue(all(tensor.is_pinned() for tensor in batch))
                pointers.append(batch[0].data_ptr())
                copies.append(batch[0].to('cuda', non_blocking=True))
        self.assertEqual(pointers[0], pointers[2])
        self.assertEqual([tensor[0, 0, 0].item() for tensor in copies], [2., 0., 1.])
        with pq.ParquetFile(self.path) as parquet:
            result = run_epoch(EchoTargets().cuda(), parquet, [2, 0, 1], batch_size=1,
                               chunk_size=1024, device='cuda', progress=False,
                               data_path=self.path, loader_workers=1)
        self.assertEqual(result['mse'], 0.)


if __name__ == '__main__':
    unittest.main()
