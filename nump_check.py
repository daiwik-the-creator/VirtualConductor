# find_bad_numpy_module.py
# Run this in your env: python find_bad_numpy_module.py > find_log.txt 2>&1
# It will attempt to import many top-level packages and log import errors/warnings.

import importlib, pkgutil, sys, traceback, warnings

# build a set of candidate top-level module names from installed packages
candidates = set()
for finder, name, ispkg in pkgutil.iter_modules():
    candidates.add(name)

# add some extra common packages that may be hidden
candidates.update(["numpy", "scipy", "numba", "opencv_python", "cv2", "sklearn", "pandas",
                   "mkl_fft", "mkl_random", "soundfile", "librosa", "torch", "torchvision",
                   "scikit_learn", "llvmlite", "matplotlib", "imageio", "soxr"])

print("Total candidates to probe:", len(candidates), file=sys.stderr)

bad = []
for name in sorted(candidates):
    try:
        # catch warnings (NumPy ABI warnings often appear as warnings)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                importlib.import_module(name)
            except Exception as e:
                print(f"IMPORT ERROR for {name!r}: {e!r}", file=sys.stderr)
                bad.append((name, "ERROR", repr(e)))
                continue

            if w:
                # print warnings captured
                for warn in w:
                    text = str(warn.message)
                    if "compiled using NumPy" in text or "_ARRAY_API" in text or "multiarray" in text:
                        print(f"WARNING for {name!r}: {text}", file=sys.stderr)
                        bad.append((name, "WARNING", text))
    except Exception as e:
        print("Unexpected probe failure for", name, "->", e, file=sys.stderr)

print("\n=== SUMMARY ===", file=sys.stderr)
if bad:
    for rec in bad:
        print(rec, file=sys.stderr)
else:
    print("No obvious package produced a NumPy ABI warning during import probe.", file=sys.stderr)
print("\nProbe finished.", file=sys.stderr)
