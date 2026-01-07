# Testing Guide for OpenReg

This document explains how to write standardized tests for OpenReg (and other PrivateUse1 backends) using PyTorch's testing infrastructure.

## Overview

OpenReg serves as a reference implementation for PrivateUse1 backend integration. To ensure quality and provide examples for other backend developers, OpenReg includes standardized tests that follow the same patterns used by in-tree PyTorch devices (CPU, CUDA, etc.).

## Test Infrastructure

PyTorch provides two main testing frameworks for device backends:

1. **DeviceTypeTestBase**: For writing device-agnostic tests that work across all device types
2. **OpInfo-based tests**: For systematically testing operators using operator metadata

## DeviceTypeTestBase Testing

### What is DeviceTypeTestBase?

`DeviceTypeTestBase` is a base class that allows you to write device-agnostic tests. Tests written using this pattern are automatically instantiated for each available device type (CPU, CUDA, PrivateUse1 backends, etc.).

### Example Usage

See `test_device_type_base.py` for a complete working example. Here's a simple example:

```python
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    dtypes,
)
from torch.testing._internal.common_utils import TestCase
from torch.testing import make_tensor

class TestMyBackend(TestCase):
    def test_basic_operation(self, device):
        """This test will run on CPU, CUDA, and OpenReg."""
        x = make_tensor((3, 4), device=device, dtype=torch.float32)
        y = x + 1
        self.assertEqual(y.device.type, torch.device(device).type)

    @dtypes(torch.float32, torch.float64)
    def test_with_dtypes(self, device, dtype):
        """This test runs for each device AND each dtype."""
        x = make_tensor((2, 2), device=device, dtype=dtype)
        self.assertEqual(x.dtype, dtype)

# Instantiate for all device types
instantiate_device_type_tests(TestMyBackend, globals())
```

### Key Concepts

1. **Device Parameter**: Test methods that take a `device` parameter are automatically instantiated for each device type.

2. **make_tensor()**: Always use `torch.testing.make_tensor()` instead of `torch.randn()` or `torch.empty()` to ensure device-agnostic tensor creation.

3. **instantiate_device_type_tests()**: This function call at module level creates device-specific test classes:
   - `TestMyBackendCPU` (inherits from `CPUTestBase`)
   - `TestMyBackendCUDA` (inherits from `CUDATestBase`)
   - `TestMyBackendOpenReg` (inherits from `PrivateUse1TestBase`)

4. **Decorators**:
   - `@dtypes(...)`: Parametrize over dtypes
   - `@onlyNativeDeviceTypes`: Only run on native devices (CPU, CUDA, Meta)
   - `@onlyCPU`, `@onlyCUDA`: Restrict to specific device types
   - `@deviceCountAtLeast(N)`: Require multiple devices

### Benefits

- **Consistency**: Tests follow the same pattern as in-tree devices
- **Coverage**: Automatically test on all available devices
- **Maintainability**: Device-agnostic code is easier to maintain
- **Documentation**: Serves as reference for other backend developers

## OpInfo-Based Testing

### What is OpInfo?

OpInfo is PyTorch's operator metadata system. Each operator has an OpInfo entry that describes:
- Supported dtypes on each device
- Sample input generation functions
- Operator variants (function, method, inplace)
- Reference implementations
- And more

### Example Usage

See `test_opinfo.py` for a complete working example. Here's a simple example:

```python
from torch.testing._internal.common_device_type import ops, OpDTypes
from torch.testing._internal.common_methods_invocations import op_db

class TestMyBackendOps(TestCase):
    @ops(op_db, allowed_dtypes=(torch.float32,))
    def test_operator(self, device, dtype, op):
        """Test runs for each operator in op_db."""
        # Get sample inputs for this operator
        samples = op.sample_inputs(device, dtype, requires_grad=False)
        sample = first_sample(self, samples)
        
        # Call the operator
        result = op(sample.input, *sample.args, **sample.kwargs)
        
        # Validate
        if isinstance(result, torch.Tensor):
            self.assertEqual(result.device.type, torch.device(device).type)

instantiate_device_type_tests(TestMyBackendOps, globals())
```

### Key Concepts

1. **@ops decorator**: Parametrizes tests over operators. Can filter by:
   - Operator list: `@ops([op1, op2, ...])`
   - All operators: `@ops(op_db)`
   - Dtype support: `allowed_dtypes=(...)`
   - Device support: `dtypes=OpDTypes.supported`

2. **OpInfo object**: The `op` parameter provides:
   - `op.name`: Operator name
   - `op.sample_inputs(device, dtype)`: Generate test inputs
   - `op.supported_dtypes(device)`: Get supported dtypes
   - `op.supports_out`: Whether operator supports `out=` argument

3. **Automatic Validation**: OpInfo tests automatically check:
   - Correctness across dtypes
   - Noncontiguous input handling
   - `out=` argument support
   - Gradient correctness (via gradcheck)
   - JIT compatibility
   - And more (see `test_ops.py` in PyTorch)

### Benefits

- **Comprehensive**: Tests many operators automatically
- **Systematic**: Ensures consistent testing across operators
- **Maintainable**: Operator metadata is centralized
- **Documentation**: OpInfo entries document operator capabilities

## Skipping Tests for PrivateUse1 Backends

When developing a PrivateUse1 backend (like OpenReg), you'll often need to skip tests that:
- Require native device behavior not yet implemented
- Test operators that aren't yet supported
- Have known issues or limitations

PyTorch provides several standard mechanisms for skipping tests. This section demonstrates all of them.

### Mechanism 1: `@onlyNativeDeviceTypes`

**Use case**: Skip a test entirely on all PrivateUse1 backends.

```python
from torch.testing._internal.common_device_type import onlyNativeDeviceTypes

@onlyNativeDeviceTypes
def test_native_device_feature(self, device):
    """This test only runs on CPU, CUDA, Meta, etc. - skipped on OpenReg."""
    # Test native device-specific behavior
    pass
```

**When to use**: When a test requires native device behavior that PrivateUse1 backends don't support (e.g., specific CUDA features, native device memory management).

### Mechanism 2: `@onlyPRIVATEUSE1`

**Use case**: Run a test only on PrivateUse1 backends, skip on native devices.

```python
from torch.testing._internal.common_device_type import onlyPRIVATEUSE1

@onlyPRIVATEUSE1
def test_privateuse1_specific_feature(self, device):
    """This test only runs on OpenReg and other PrivateUse1 backends."""
    # Test PrivateUse1-specific functionality
    pass
```

**When to use**: When testing PrivateUse1-specific features that don't exist on native devices.

### Mechanism 3: `@skipPRIVATEUSE1If`

**Use case**: Conditionally skip on PrivateUse1 based on a runtime condition.

```python
from torch.testing._internal.common_device_type import skipPRIVATEUSE1If

# Skip if a feature isn't available
@skipPRIVATEUSE1If(not has_fft_support, "FFT not yet implemented in OpenReg")
def test_fft_operations(self, device):
    """This test is skipped on OpenReg if FFT support isn't available."""
    pass
```

**When to use**: When you need to check a condition at test definition time (e.g., feature flags, version checks).

### Mechanism 4: Runtime Skip with `self.skipTest()`

**Use case**: Skip based on dynamic runtime conditions.

```python
def test_conditional_operator(self, device):
    """Skip at runtime based on device capabilities."""
    device_type = torch.device(device).type
    privateuse1_backend_name = torch._C._get_privateuse1_backend_name()
    
    if device_type == privateuse1_backend_name:
        # Check if feature is available
        if not hasattr(torch_openreg, 'some_feature'):
            self.skipTest(f"Feature not available on {device_type}")
    
    # Continue with test
    pass
```

**When to use**: When skip decision depends on test state, device capabilities, or other runtime information.

### Mechanism 5: `skipOps()` for Operator-Specific Skips

**Use case**: Skip specific operators for a device type in OpInfo tests.

```python
from torch.testing._internal.common_methods_invocations import skipOps

# Define operators to skip
def _skip_op(op_name, variant_name="", *, device_type=None, dtypes=None):
    """Helper to create skip tuple: (op_name, variant_name, device_type, dtypes, False)"""
    return (op_name, variant_name, device_type, dtypes, False)

_openreg_backend_name = torch._C._get_privateuse1_backend_name()

# Skip FFT operators on OpenReg
_openreg_test_skips = {
    _skip_op("fft_fft", device_type=_openreg_backend_name, dtypes=(torch.float32,)),
    _skip_op("fft_fft2", device_type=_openreg_backend_name),
    # Skip specific variant
    _skip_op("normal", "in_place", device_type=_openreg_backend_name, dtypes=(torch.float32,)),
}

_openreg_test_skips_tuple = tuple(_openreg_test_skips)

class TestMyBackendOps(TestCase):
    @skipOps("TestMyBackendOps", "test_op_basic_functionality", _openreg_test_skips_tuple)
    @ops(op_db, allowed_dtypes=(torch.float32,))
    def test_op_basic_functionality(self, device, dtype, op):
        """FFT operators will be skipped on OpenReg."""
        pass

# Or apply at instantiation:
instantiate_device_type_tests(
    TestMyBackendOps,
    globals(),
    skipOps("TestMyBackendOps", "test_op_basic_functionality", _openreg_test_skips_tuple)
)
```

**When to use**: When you know ahead of time which operators don't work on your backend. More efficient than runtime skipping.

**Format**: `(op_name, variant_name, device_type, dtypes, expected_failure)`
- `op_name`: Operator name (e.g., "fft_fft")
- `variant_name`: Optional variant (e.g., "" for default, "in_place" for inplace)
- `device_type`: Device to skip on (use `torch._C._get_privateuse1_backend_name()`)
- `dtypes`: Tuple of dtypes to skip (e.g., `(torch.float32, torch.float64)`)
- `expected_failure`: `True` for `xfail`, `False` for `skip`

### Mechanism 6: Runtime Skip in OpInfo Tests

**Use case**: Skip operators dynamically within OpInfo tests.

```python
@ops(op_db, allowed_dtypes=(torch.float32,))
def test_operator(self, device, dtype, op):
    """Skip unsupported operators at runtime."""
    device_type = torch.device(device).type
    privateuse1_backend_name = torch._C._get_privateuse1_backend_name()
    
    if device_type == privateuse1_backend_name:
        unsupported_ops = {"fft_fft", "fft_fft2", "some_other_op"}
        if op.name in unsupported_ops:
            self.skipTest(f"{op.name} is not yet supported on {device_type}")
    
    # Continue with test
    pass
```

**When to use**: When skip decision depends on operator metadata, test state, or other runtime information.

### Summary: Which Mechanism to Use?

| Mechanism | When to Use | Efficiency |
|-----------|-------------|------------|
| `@onlyNativeDeviceTypes` | Test requires native device behavior | High (compile-time) |
| `@onlyPRIVATEUSE1` | Test PrivateUse1-specific features | High (compile-time) |
| `@skipPRIVATEUSE1If` | Conditional skip based on compile-time condition | High (compile-time) |
| `self.skipTest()` | Dynamic skip based on runtime condition | Medium (runtime check) |
| `skipOps()` | Skip specific operators (known ahead of time) | High (compile-time) |
| Runtime skip in OpInfo | Dynamic skip based on operator or runtime state | Medium (runtime check) |

**Best Practices**:
1. Use compile-time mechanisms (`@onlyNativeDeviceTypes`, `skipOps()`) when possible - they're more efficient
2. Use runtime mechanisms (`self.skipTest()`) for dynamic conditions
3. Document why tests are skipped with clear messages
4. Track skipped tests and work towards removing skips as backend support improves

## Running Tests

### Prerequisites

Before running tests, ensure OpenReg is built and installed. The test runner will automatically build it if needed.

### Method 1: Using PyTorch Test Runner (Recommended)

The PyTorch test runner automatically builds OpenReg and runs all tests:

```bash
# From PyTorch root directory
# Run all OpenReg tests
# IMPORTANT: Use --include (or -i) to specify which tests to run
python test/run_test.py --include test_openreg -v
```

**Note**: You must use `--include test_openreg` (or `-i test_openreg`). The test runner defaults to running all tests, so you need to explicitly include only `test_openreg`. If you just pass `test_openreg` as a positional argument, it will be treated as a pytest filter and cause errors.

This will:
1. Build the OpenReg extension if needed
2. Discover and run all tests in `torch_openreg/tests/`
3. Include the new DeviceTypeTestBase and OpInfo tests

### Method 2: Run Individual Test Files Directly

You can run test files directly using Python's unittest module, but **OpenReg must be built first**:

```bash
# From PyTorch root directory

# Step 1: Build OpenReg extension
cd test/cpp_extensions/open_registration_extension/torch_openreg
python setup.py build_ext --inplace
cd ../../../../..

# Step 2: Run tests (from PyTorch root)
# Run DeviceTypeTestBase example tests
python test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py

# Run OpInfo example tests
python test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_opinfo.py
```

**Note**: If you get `ModuleNotFoundError: No module named 'torch_openreg'`, you need to build OpenReg first (see Step 1 above). Alternatively, use Method 1 which builds it automatically.

### Method 3: Using pytest (More Flexible)

pytest provides more flexible test selection, but **OpenReg must be built first**:

```bash
# Step 1: Build OpenReg extension (required before using pytest)
cd test/cpp_extensions/open_registration_extension/torch_openreg
python setup.py build_ext --inplace
cd ../../../../..

# Step 2: Run tests with pytest (from PyTorch root)
# Run all tests in the tests directory
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/ -v

# Run a specific test file
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -v

# Run a specific test class
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py::TestOpenRegDeviceType -v

# Run a specific test method (note: device-specific instantiation)
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py::TestOpenRegDeviceTypeOpenReg::test_basic_tensor_creation_openreg -v

# Run all tests matching a pattern
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/ -k "test_basic" -v

# Run only DeviceTypeTestBase tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/ -k "DeviceType" -v

# Run only OpInfo tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/ -k "OpInfo" -v
```

### Method 4: Run Tests for Specific Device Types

Since DeviceTypeTestBase tests are instantiated for each device type, you can filter:

```bash
# Run only OpenReg device tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -k "openreg" -v

# Run only CPU tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -k "cpu" -v

# Run only CUDA tests (if CUDA is available)
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -k "cuda" -v
```

### Method 5: Run Tests with Environment Variables

You can control which device types are tested using environment variables:

```bash
# Only test on CPU
PYTORCH_TESTING_DEVICE_ONLY_FOR=cpu python test/run_test.py -v test_openreg

# Test on all devices except CPU
PYTORCH_TESTING_DEVICE_EXCEPT_FOR=cpu python test/run_test.py -v test_openreg

# Only test on OpenReg (privateuse1)
PYTORCH_TESTING_DEVICE_ONLY_FOR=openreg python test/run_test.py -v test_openreg
```

### Understanding Test Names

When using DeviceTypeTestBase, tests are automatically instantiated with device-specific names:

- Original: `test_basic_tensor_creation(device)`
- Instantiated as:
  - `test_basic_tensor_creation_cpu`
  - `test_basic_tensor_creation_cuda` (if CUDA available)
  - `test_basic_tensor_creation_openreg` (if OpenReg available)

For OpInfo tests with dtype parametrization:
- Original: `test_op_basic_functionality(device, dtype, op)`
- Instantiated as:
  - `test_op_basic_functionality_add_cpu_float32`
  - `test_op_basic_functionality_add_openreg_float32`
  - etc.

### Debugging Failed Tests

If a test fails, you can get more information:

```bash
# Run with verbose output and show print statements
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -v -s

# Run with extra verbose output
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -vv

# Run a single test and drop into debugger on failure
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py::TestOpenRegDeviceTypeOpenReg::test_basic_tensor_creation_openreg --pdb
```

### Quick Test Examples

Here are some quick commands to verify the tests work:

```bash
# Quick smoke test - run one simple test
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py::TestOpenRegDeviceTypeOpenReg::test_basic_tensor_creation_openreg -v

# Test all tensor creation tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_device_type_base.py -k "tensor_creation" -v

# Test all OpInfo basic functionality tests
python -m pytest test/cpp_extensions/open_registration_extension/torch_openreg/tests/test_opinfo.py -k "test_op_basic_functionality" -v
```

## Best Practices

1. **Use make_tensor()**: Always use `torch.testing.make_tensor()` for device-agnostic tensor creation.

2. **Test Device Placement**: Always verify tensors are on the correct device:
   ```python
   self.assertEqual(result.device.type, torch.device(device).type)
   ```

3. **Handle Multiple Outputs**: Some operators return tuples:
   ```python
   if isinstance(result, torch.Tensor):
       # Single tensor output
   elif isinstance(result, (tuple, list)):
       # Multiple outputs
   ```

4. **Skip Appropriately**: Use `self.skipTest()` for tests that don't apply:
   ```python
   if not op.supports_out:
       self.skipTest(f"{op.name} does not support out=")
   ```

5. **Filter Operators**: When developing, test a small subset first:
   ```python
   _SELECTED_OPS = [op for op in op_db if op.name in ["add", "mul"]]
   ```

6. **Document Skips**: Use `skipOps` or `xfail` to document known issues:
   ```python
   _skips = {
       skip("unsupported_op"),
       xfail("buggy_op"),
   }
   ```

## Integration with CI

These standardized tests ensure:

1. **Stability**: OpenReg integration mechanisms are tested continuously
2. **Compatibility**: OpenReg works with PyTorch's testing infrastructure
3. **Documentation**: Tests serve as examples for other backend developers
4. **Quality**: Issues are caught early through automated testing

## Further Reading

- `torch/testing/_internal/common_device_type.py`: DeviceTypeTestBase implementation
- `torch/testing/_internal/opinfo/core.py`: OpInfo system documentation
- `test/test_ops.py`: Comprehensive OpInfo test examples
- `test/test_torch.py`: DeviceTypeTestBase usage examples

## Questions?

If you have questions about writing tests for OpenReg or other PrivateUse1 backends:

1. Check existing test files in `torch_openreg/tests/`
2. Look at examples in PyTorch's `test/` directory
3. Review the OpInfo documentation in `torch/testing/_internal/opinfo/core.py`
4. File an issue on the PyTorch GitHub repository

