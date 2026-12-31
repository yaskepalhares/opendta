from ipykernel.kernelapp import IPKernelApp

from .kernel import OpenDTAKernel

if __name__ == "__main__":
    IPKernelApp.launch_instance(kernel_class=OpenDTAKernel)
