"""
00_check_env.py
Run this FIRST. Confirms every dependency imports cleanly and reports your
device (CPU/GPU) and ffmpeg availability before you touch the dataset.

Run in PyCharm:  right-click -> Run '00_check_env'
Or terminal:     python 00_check_env.py
"""
import sys
import shutil
import importlib

CHECKS = [
    ("numpy", None),
    ("pandas", None),
    ("tqdm", None),
    ("faster_whisper", None),
    ("librosa", None),
    ("parselmouth", "praat-parselmouth"),
    ("soundfile", None),
    ("cv2", "opencv-python"),
    ("mediapipe", None),
    ("transformers", None),
    ("sentence_transformers", None),
    ("torch", None),
    ("sklearn", "scikit-learn"),
    ("scipy", None),
]


def main():
    print(f"Python: {sys.version.split()[0]}  (3.11 recommended)\n")

    ok, failed = [], []
    for module, pip_name in CHECKS:
        try:
            m = importlib.import_module(module)
            ver = getattr(m, "__version__", "?")
            ok.append(f"  OK   {module:<22} {ver}")
        except Exception as e:  # noqa: BLE001
            failed.append((pip_name or module, str(e)))

    print("\n".join(ok))

    # --- device report ---
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\nGPU:    {torch.cuda.get_device_name(0)} (CUDA available)")
        else:
            print("\nGPU:    none detected — pipeline will run on CPU (fine, just slower)")
    except Exception:  # noqa: BLE001
        print("\nGPU:    could not query torch")

    # --- ffmpeg report ---
    if shutil.which("ffmpeg"):
        print("ffmpeg: found on system PATH")
    else:
        try:
            import imageio_ffmpeg
            print(f"ffmpeg: bundled via imageio-ffmpeg -> {imageio_ffmpeg.get_ffmpeg_exe()}")
        except Exception:  # noqa: BLE001
            print("ffmpeg: NOT found. Install ffmpeg or `pip install imageio-ffmpeg`")

    # --- summary ---
    if failed:
        print("\n--- MISSING / BROKEN ---")
        for pip_name, err in failed:
            print(f"  pip install {pip_name}   ({err.splitlines()[0]})")
        print("\nFix the above, then re-run this script.")
        sys.exit(1)

    print("\nAll dependencies OK. You're ready for 01_inspect_recruitview.py")


if __name__ == "__main__":
    main()
