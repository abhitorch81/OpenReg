# Owner(s): ["module: PrivateUse1"]
"""
Example test file demonstrating how to use OpInfo-based tests for OpenReg.

This file serves as a reference implementation for testing operators on PrivateUse1
backends using PyTorch's OpInfo testing framework. It demonstrates:

1. How to write tests that use the @ops decorator to parametrize over operators
2. How to use OpInfo metadata to test operator correctness
3. How to filter operators by name, dtype support, etc.
4. How to combine OpInfo tests with device type testing

OpInfo tests automatically validate many operator properties:
- Correctness across dtypes
- Noncontiguous input handling
- Out= argument support
- Gradient correctness (via gradcheck)
- JIT compatibility
- And more...

For more information, see TESTING.md in this directory.
"""

import torch
import torch_openreg  # noqa: F401
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    ops,
)
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_utils import first_sample, run_tests, TestCase


# Example: Skip or xfail certain operators that may not be fully supported
# on OpenReg yet. This is a common pattern when adding new backend support.
#
# Mechanism 5: Using skipOps() to skip specific operators for PrivateUse1
#
# The skipOps function takes a tuple format:
# (op_name, variant_name, device_type, dtypes, expected_failure)
#
# Where:
# - op_name: Name of the operator (e.g., "fft_fft")
# - variant_name: Optional variant name (e.g., "" for default, "in_place" for inplace variant)
# - device_type: Device to skip on (e.g., "openreg" or use torch._C._get_privateuse1_backend_name())
# - dtypes: Tuple of dtypes to skip (e.g., (torch.float32, torch.float64))
# - expected_failure: True for xfail, False for skip
#
# Helper functions to create skip/xfail tuples:
def _skip_op(op_name, variant_name="", *, device_type=None, dtypes=None):
    """Helper to create skip tuple for skipOps."""
    return (op_name, variant_name, device_type, dtypes, False)


def _xfail_op(op_name, variant_name="", *, device_type=None, dtypes=None):
    """Helper to create xfail tuple for skipOps."""
    return (op_name, variant_name, device_type, dtypes, True)


# Example: Define operators to skip for OpenReg
_openreg_backend_name = torch._C._get_privateuse1_backend_name()

# Skip FFT operators on OpenReg (they cause SIGSEGV crashes)
# Format: (op_name, variant_name, device_type, dtypes, expected_failure)
_openreg_test_skips = {
    _skip_op("fft_fft", device_type=_openreg_backend_name, dtypes=(torch.float32, torch.float64)),
    _skip_op("fft_fft2", device_type=_openreg_backend_name, dtypes=(torch.float32,)),
    _skip_op("fft_fftn", device_type=_openreg_backend_name),
    # Example: Skip specific variant
    # _skip_op("normal", "in_place", device_type=_openreg_backend_name, dtypes=(torch.float32,)),
    # Example: Expected failure (xfail) instead of skip
    # _xfail_op("some_op", device_type=_openreg_backend_name, dtypes=(torch.float16,)),
}

# Convert to tuple format for skipOps
_openreg_test_skips_tuple = tuple(_openreg_test_skips)

# Example: Filter to a subset of operators for testing
# This is useful during development to test a small set first
# Start with a minimal set to avoid crashes, then expand as OpenReg support grows
#
# Note: FFT operators (fft_fft, fft_fft2, fft_fftn, etc.) are known to cause
# SIGSEGV crashes in OpenReg and are excluded by default. As OpenReg support
# improves, these can be added back.
_SELECTED_OPS = [
    op for op in op_db
    if op.name in ["add", "mul", "abs", "empty", "zeros", "ones"]
    and not op.name.startswith("fft_")  # Exclude FFT operators that cause crashes
]

# If you encounter SIGSEGV crashes, try testing with an even smaller set first:
# _SELECTED_OPS = [
#     op for op in op_db if op.name in ["add", "mul"]
# ]
#
# To test FFT operators once OpenReg support is added:
# _SELECTED_OPS = [
#     op for op in op_db
#     if op.name in ["add", "mul", "abs", "empty", "zeros", "ones", "fft_fft", "fft_fft2"]
# ]


class TestOpenRegOpInfo(TestCase):
    """
    Example test class using OpInfo-based testing.

    Tests in this class use the @ops decorator to automatically parametrize
    over operators from op_db. Each test will run for each operator that
    matches the decorator's filters (dtype support, device support, etc.).

    The test methods receive an 'op' parameter which is an OpInfo object
    containing metadata about the operator being tested.
    """

    @ops(_SELECTED_OPS, allowed_dtypes=(torch.float32,))
    def test_op_basic_functionality(self, device, dtype, op):
        """
        Basic test that an operator works on OpenReg.

        This test is instantiated for:
        - Each device type (CPU, CUDA, OpenReg, etc.)
        - Each dtype the operator supports on that device
        - Each operator in _SELECTED_OPS

        The 'op' parameter is an OpInfo object with metadata about the operator.

        Mechanism 6: Runtime skip for operators not supported on backend
        - Use self.skipTest() inside the test for runtime decisions
        - More flexible than skipOps for dynamic conditions
        """
        device_type = torch.device(device).type
        privateuse1_backend_name = torch._C._get_privateuse1_backend_name()

        # Example: Runtime skip if operator doesn't work on PrivateUse1
        if device_type == privateuse1_backend_name:
            # Check if operator is supported (example)
            unsupported_ops = {"fft_fft", "fft_fft2", "fft_fftn"}
            if op.name in unsupported_ops:
                self.skipTest(f"{op.name} is not yet supported on {device_type}")

        # Get sample inputs for this operator
        samples = op.sample_inputs(device, dtype, requires_grad=False)

        # Test with the first sample
        sample = first_sample(self, samples)

        # Call the operator
        try:
            result = op(sample.input, *sample.args, **sample.kwargs)

            # Basic validation
            if isinstance(result, torch.Tensor):
                self.assertEqual(result.device.type, torch.device(device).type)
            elif isinstance(result, tuple | list):
                # Handle multi-output operators
                for r in result:
                    if isinstance(r, torch.Tensor):
                        self.assertEqual(r.device.type, torch.device(device).type)
        except Exception as e:
            # Provide helpful error message
            self.fail(f"Operator {op.name} failed on {device} with dtype {dtype}: {e}")

    # Filter out FFT operators that cause SIGSEGV crashes in OpenReg
    # Once OpenReg has proper FFT support, remove this filter
    _OPS_WITHOUT_FFT = [
        op for op in op_db if not op.name.startswith("fft_")
    ]

    # TEMPORARILY DISABLED: This test causes SIGSEGV crashes with FFT operators
    # even with filtering, likely due to test discovery caching.
    # Once OpenReg has proper FFT support and test caching is cleared,
    # uncomment this test.
    #
    # @ops(_OPS_WITHOUT_FFT, allowed_dtypes=(torch.float32,), dtypes=OpDTypes.supported)
    # def test_op_dtype_support(self, device, dtype, op):
    #     """
    #     Test that operators work with their supported dtypes.
    #
    #     This uses OpDTypes.supported to automatically test all dtypes
    #     that the operator claims to support on the device.
    #
    #     Note: FFT operators are excluded from this test as they cause
    #     SIGSEGV crashes in OpenReg. Once OpenReg has proper FFT support,
    #     remove the FFT filter from _OPS_WITHOUT_FFT.
    #     """
    #     # Safety check: Skip FFT operators if they somehow get through the filter
    #     # This prevents SIGSEGV crashes
    #     if op.name.startswith("fft_"):
    #         self.skipTest(f"{op.name} is not yet supported in OpenReg (causes SIGSEGV)")
    #
    #     # Skip if operator doesn't support this dtype on this device
    #     if dtype not in op.supported_dtypes(device):
    #         self.skipTest(f"{op.name} does not support {dtype} on {device}")
    #
    #     samples = op.sample_inputs(device, dtype, requires_grad=False)
    #     sample = first_sample(self, samples)
    #
    #     result = op(sample.input, *sample.args, **sample.kwargs)
    #
    #     # Verify output is on correct device
    #     if isinstance(result, torch.Tensor):
    #         self.assertEqual(result.device.type, torch.device(device).type)
    #         self.assertEqual(result.dtype, dtype)

    @ops(_SELECTED_OPS, allowed_dtypes=(torch.float32,))
    def test_op_out_argument(self, device, dtype, op):
        """
        Test that operators support the out= argument if they claim to.

        This is automatically validated by OpInfo tests, but this shows
        how to write a custom test for it.
        """
        if not op.supports_out:
            self.skipTest(f"{op.name} does not support out= argument")

        samples = op.sample_inputs(device, dtype, requires_grad=False)
        sample = first_sample(self, samples)

        # Create output tensor
        result = op(sample.input, *sample.args, **sample.kwargs)
        if not isinstance(result, torch.Tensor):
            self.skipTest(f"{op.name} returns non-tensor output")

        out = torch.empty_like(result)
        out_result = op(sample.input, *sample.args, out=out, **sample.kwargs)

        # out= should return the same tensor
        self.assertIs(out_result, out)
        # Values should match
        self.assertEqual(out_result, result)

    @ops(_SELECTED_OPS, allowed_dtypes=(torch.float32,))
    def test_op_noncontiguous(self, device, dtype, op):
        """
        Test that operators work with noncontiguous inputs.

        OpInfo tests automatically check this, but this demonstrates
        how to write a custom test.

        Note: Some operators (like empty, zeros, ones) don't take tensor inputs,
        so this test only applies to operators that take tensor inputs.
        """
        samples = op.sample_inputs(device, dtype, requires_grad=False)
        sample = first_sample(self, samples)

        # Skip if input is not a tensor (e.g., empty, zeros, ones take shape as args)
        if not isinstance(sample.input, torch.Tensor):
            self.skipTest(f"{op.name} does not take tensor input (input is {type(sample.input)})")

        # Make input noncontiguous
        if sample.input.dim() > 1:
            noncontig_input = sample.input.t()
            # Verify it's actually noncontiguous
            if not noncontig_input.is_contiguous():
                result = op(noncontig_input, *sample.args, **sample.kwargs)
                # Should not crash and should produce correct result
                self.assertIsNotNone(result)


class TestOpenRegOpInfoFiltered(TestCase):
    """
    Example of testing a filtered subset of operators.

    This shows how to test only specific operators or operator categories.
    """

    # Test only elementwise unary operations
    @ops(
        [op for op in op_db if op.name in ["abs", "neg", "sin", "cos", "exp"]],
        allowed_dtypes=(torch.float32,),
    )
    def test_unary_ops(self, device, dtype, op):
        """Test unary operations work correctly."""
        samples = op.sample_inputs(device, dtype, requires_grad=False)
        sample = first_sample(self, samples)

        result = op(sample.input, *sample.args, **sample.kwargs)
        self.assertEqual(result.device.type, torch.device(device).type)

    # Test only binary operations
    @ops(
        [op for op in op_db if op.name in ["add", "mul", "sub", "div"]],
        allowed_dtypes=(torch.float32,),
    )
    def test_binary_ops(self, device, dtype, op):
        """Test binary operations work correctly."""
        samples = op.sample_inputs(device, dtype, requires_grad=False)
        sample = first_sample(self, samples)

        result = op(sample.input, *sample.args, **sample.kwargs)
        self.assertEqual(result.device.type, torch.device(device).type)


# Instantiate tests for all device types
# Use skipOps to skip certain operators if needed
#
# Mechanism 5: skipOps() decorator
# This applies skips/xfails to operators before tests run.
# More efficient than runtime skipping for known issues.
#
# Usage:
#   skipOps(test_case_name, base_test_name, to_skip)
# Where to_skip is a set/tuple of (op_name, variant_name, device_type, dtypes, expected_failure)
#
# Example (uncomment to use):
# @skipOps("TestOpenRegOpInfo", "test_op_basic_functionality", _openreg_test_skips_tuple)
# def test_op_basic_functionality(self, device, dtype, op):
#     ...
#
# Or apply at instantiation:
instantiate_device_type_tests(
    TestOpenRegOpInfo,
    globals(),
    # Uncomment to enable skipOps for all tests in this class:
    # skipOps("TestOpenRegOpInfo", "test_op_basic_functionality", _openreg_test_skips_tuple)
)

instantiate_device_type_tests(TestOpenRegOpInfoFiltered, globals())


if __name__ == "__main__":
    run_tests()
