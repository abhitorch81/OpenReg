# Quick Guide: Running OpenReg Tests

This is a quick reference for running the new standardized tests for OpenReg.

## Quick Start

```bash
# From PyTorch root directory - Run all OpenReg tests (recommended)
# IMPORTANT: Use --include (or -i) to specify which tests to run
python test/run_test.py --include test_openreg -v
```

**Note**: You must use `--include test_openreg` (or `-i test_openreg`). The test runner defaults to running all tests, so you need to explicitly include only `test_openreg`.

## Run Specific Test Files

```bash
# DeviceTypeTestBase example tests
python test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py

# OpInfo example tests
python test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_opinfo.py
```

## Using pytest (More Control)

```bash
# All tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/ -v

# Specific file
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -v

# Filter by test name pattern
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/ -k "test_basic" -v

# Only OpenReg device tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -k "openreg" -v

# Only OpInfo tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/ -k "OpInfo" -v
```

## Test a Single Test Method

```bash
# Example: test basic tensor creation on OpenReg
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py::TestOpenRegDeviceTypeOpenReg::test_basic_tensor_creation_openreg -v
```

## Filter by Device Type

```bash
# Only CPU tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -k "cpu" -v

# Only OpenReg tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -k "openreg" -v
```

## Debugging

```bash
# Verbose output with print statements
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -v -s

# Drop into debugger on failure
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py --pdb
```

For more detailed information, see [TESTING.md](./TESTING.md).

