# Owner(s): ["module: PrivateUse1"]
"""
Example test file demonstrating how to use DeviceTypeTestBase for OpenReg.

This file serves as a reference implementation for testing PrivateUse1 backends
using PyTorch's standard device type testing framework. It demonstrates:

1. How to create test classes that inherit from DeviceTypeTestBase
2. How to write device-agnostic tests that work across all device types
3. How to use instantiate_device_type_tests to generate device-specific test variants
4. How to use decorators like @dtypes, @onlyNativeDeviceTypes, etc.

For more information, see TESTING.md in this directory.
"""

import torch
import torch_openreg  # noqa: F401
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyNativeDeviceTypes,
    onlyPRIVATEUSE1,
    skipPRIVATEUSE1If,
)
from torch.testing._internal.common_utils import run_tests, TestCase


class TestOpenRegDeviceType(TestCase):
    """
    Example test class using DeviceTypeTestBase pattern.

    Tests in this class will be instantiated for each available device type
    (CPU, CUDA, and PrivateUse1 backends like OpenReg) via instantiate_device_type_tests.

    Each test method that takes a 'device' parameter will be automatically
    instantiated for each device type, creating test methods like:
    - test_basic_tensor_creation_cpu
    - test_basic_tensor_creation_cuda
    - test_basic_tensor_creation_openreg
    """

    def test_basic_tensor_creation(self, device):
        """Test basic tensor creation on the device."""
        # Use make_tensor helper to create device-agnostic tensors
        x = make_tensor((3, 4), device=device, dtype=torch.float32)
        self.assertEqual(x.device.type, torch.device(device).type)
        self.assertEqual(x.shape, torch.Size([3, 4]))
        self.assertEqual(x.dtype, torch.float32)

    def test_tensor_operations(self, device):
        """Test basic tensor operations on the device."""
        x = make_tensor((2, 3), device=device, dtype=torch.float32)
        y = make_tensor((2, 3), device=device, dtype=torch.float32)

        # Test addition
        z = x + y
        self.assertEqual(z.device.type, torch.device(device).type)
        self.assertEqual(z.shape, x.shape)

        # Test multiplication
        w = x * y
        self.assertEqual(w.device.type, torch.device(device).type)

    @dtypes(torch.float32, torch.float64)
    def test_tensor_with_dtypes(self, device, dtype):
        """
        Test that works with multiple dtypes.

        This test will be instantiated for each device type AND each dtype,
        creating tests like:
        - test_tensor_with_dtypes_cpu_float32
        - test_tensor_with_dtypes_cpu_float64
        - test_tensor_with_dtypes_openreg_float32
        - test_tensor_with_dtypes_openreg_float64
        """
        x = make_tensor((3, 3), device=device, dtype=dtype)
        self.assertEqual(x.dtype, dtype)
        self.assertEqual(x.device.type, torch.device(device).type)

        # Test that operations preserve dtype
        y = x * 2
        self.assertEqual(y.dtype, dtype)

    @onlyNativeDeviceTypes
    def test_device_specific_behavior(self, device):
        """
        Test that only runs on native device types (CPU, CUDA, Meta).

        This decorator can be used to skip tests on PrivateUse1 backends
        if they require specific native device behavior.

        Mechanism 1: @onlyNativeDeviceTypes
        - Skips the test on all PrivateUse1 backends (including OpenReg)
        - Use when a test requires native device behavior that PrivateUse1 doesn't support
        """
        x = make_tensor((2, 2), device=device, dtype=torch.float32)
        # This test would only run on CPU, CUDA, Meta, etc.
        # It would be skipped for OpenReg unless OpenReg is considered native
        self.assertIsNotNone(x)

    @onlyPRIVATEUSE1
    def test_privateuse1_only_behavior(self, device):
        """
        Test that only runs on PrivateUse1 backends (like OpenReg).

        This decorator ensures the test only runs on PrivateUse1 devices,
        skipping it on CPU, CUDA, and other native devices.

        Mechanism 2: @onlyPRIVATEUSE1
        - Only runs on PrivateUse1 backends (e.g., OpenReg)
        - Skips on CPU, CUDA, Meta, etc.
        - Use when testing PrivateUse1-specific features
        """
        x = make_tensor((2, 2), device=device, dtype=torch.float32)
        # This test only runs on OpenReg and other PrivateUse1 backends
        self.assertIsNotNone(x)
        # Example: Test PrivateUse1-specific functionality
        # self.assertTrue(hasattr(torch_openreg, 'some_specific_feature'))

    @skipPRIVATEUSE1If(True, "Example: Skip if condition is met")
    def test_conditional_skip_privateuse1(self, device):
        """
        Test that conditionally skips on PrivateUse1 backends.

        Mechanism 3: @skipPRIVATEUSE1If(condition, reason)
        - Skips on PrivateUse1 if condition is True
        - Use when you need runtime condition checking
        - Example: Skip if a feature is not yet implemented in OpenReg

        In practice, you'd check a condition like:
        @skipPRIVATEUSE1If(not has_fft_support, "FFT not yet implemented in OpenReg")
        """
        x = make_tensor((2, 2), device=device, dtype=torch.float32)
        self.assertIsNotNone(x)

    def test_runtime_skip_privateuse1(self, device):
        """
        Test that uses runtime skipping for PrivateUse1.

        Mechanism 4: Runtime skip with self.skipTest()
        - Allows dynamic skipping based on runtime conditions
        - More flexible than decorators for complex conditions
        - Use when skip decision depends on test state or device capabilities
        """
        device_type = torch.device(device).type
        privateuse1_backend_name = torch._C._get_privateuse1_backend_name()

        # Example: Skip if this is a PrivateUse1 device and a feature isn't available
        if device_type == privateuse1_backend_name:
            # Check if feature is available (example)
            # if not hasattr(torch_openreg, 'some_feature'):
            #     self.skipTest(f"Feature not available on {device_type}")
            pass

        x = make_tensor((2, 2), device=device, dtype=torch.float32)
        self.assertIsNotNone(x)

    def test_tensor_to_device(self, device):
        """Test tensor movement between devices."""
        # Create tensor on CPU first
        x_cpu = make_tensor((3, 3), device="cpu", dtype=torch.float32)

        # Move to target device
        x_device = x_cpu.to(device=device)
        self.assertEqual(x_device.device.type, torch.device(device).type)

        # Move back to CPU
        x_back = x_device.to(device="cpu")
        self.assertEqual(x_back.device.type, "cpu")
        # Values should be preserved
        self.assertEqual(x_cpu, x_back)

    def test_empty_tensor(self, device):
        """Test empty tensor creation on device."""
        x = torch.empty((2, 3), device=device, dtype=torch.float32)
        self.assertEqual(x.device.type, torch.device(device).type)
        self.assertEqual(x.shape, torch.Size([2, 3]))

    def test_zeros_ones(self, device):
        """Test zeros and ones factory functions on device."""
        zeros = torch.zeros((2, 3), device=device, dtype=torch.float32)
        ones = torch.ones((2, 3), device=device, dtype=torch.float32)

        self.assertEqual(zeros.device.type, torch.device(device).type)
        self.assertEqual(ones.device.type, torch.device(device).type)

        # Verify values - compare with tensors on the same device
        expected_zeros = torch.zeros((2, 3), device=device, dtype=torch.float32)
        expected_ones = torch.ones((2, 3), device=device, dtype=torch.float32)
        self.assertTrue(torch.allclose(zeros, expected_zeros))
        self.assertTrue(torch.allclose(ones, expected_ones))


# This call instantiates TestOpenRegDeviceType for each available device type.
# It creates new test classes like:
# - TestOpenRegDeviceTypeCPU (inherits from CPUTestBase)
# - TestOpenRegDeviceTypeCUDA (inherits from CUDATestBase)  # noqa: W291
# - TestOpenRegDeviceTypeOpenReg (inherits from PrivateUse1TestBase)
#
# Each test method is then instantiated with the appropriate device string.
# The 'only_for' parameter can restrict which device types get instantiated.
# The 'except_for' parameter can exclude certain device types.
instantiate_device_type_tests(TestOpenRegDeviceType, globals())


if __name__ == "__main__":
    run_tests()
