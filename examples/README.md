# Read-only examples

From the repository root, after the editable installation:

```bash
python examples/inspect_dataset.py materials/graphite.h5
python examples/reconstruct_spectrum.py materials/graphite.h5 1
```

The first command requires NumPy and PyTables only. The second additionally requires the compatible TARA installation and prints the reconstructed physical support and integral. Sample ID 0 denotes the unperturbed reference. The examples read the file without modifying it or requiring original source inputs. They do not run NJOY or NCrystal and are not a stable utilization library. Neither example generates a dataset; supply a valid schema-6 HDF5 file first.
