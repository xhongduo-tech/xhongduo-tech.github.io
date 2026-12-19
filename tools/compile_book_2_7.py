"""Offline target check, using the Triton 3.9 compiler interface. Does not launch CUDA."""
import os
if os.environ.get("TRITON_INTERPRET") == "1":
    raise RuntimeError("Unset TRITON_INTERPRET before the offline target check.")

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton_book_2_7 import add_kernel, softmax_kernel


def run():
    for fn, n, sizes in [(add_kernel, 3, [256]), (softmax_kernel, 2, [1, 8, 64, 512, 1024])]:
        types = ["*fp32"]*n + ["i32", "constexpr"]
        for block in sizes:
            src = ASTSource(fn, signature=dict(zip(fn.arg_names, types, strict=True)),
                            constexprs={"BLOCK": block})
            compiled = triton.compile(src, target=GPUTarget("cuda", 80, 32),
                                      options={"num_warps": 4})
            assert ".target sm_80" in compiled.asm["ptx"]
            assert len(compiled.asm["cubin"]) > 0
            print(fn.__name__, block, "sm_80", "ok")


if __name__ == "__main__":
    run()
