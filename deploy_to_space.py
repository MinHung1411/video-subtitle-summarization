import os
import sys
import io
import argparse

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from huggingface_hub import HfApi, SpaceHardware

SPACE_REPO_ID = "minhunhooo/video-subtitle-summarization"
DEPLOY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deploy-huggingface")

def main():
    parser = argparse.ArgumentParser(description="Deploy Video Subtitle Summarization App to HF Spaces")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face Write Token")
    parser.add_argument("--repo_id", type=str, default=SPACE_REPO_ID)
    parser.add_argument("--message", type=str, default="Update app and configure CPU runtime")
    parser.add_argument(
        "--hardware",
        type=str,
        default=None,
        choices=[h.value for h in SpaceHardware],
        help="Optional HF Space hardware tier (e.g., cpu-basic, cpu-upgrade, zero-a10g)"
    )
    parser.add_argument(
        "--hardware-only",
        action="store_true",
        help="Only update Space hardware without re-uploading files"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete remote files not present in deploy-huggingface (useful when migrating/overwriting another Space)"
    )
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        print("[!] Token not provided via --token or HF_TOKEN environment variable.")
        token = input("Enter your Hugging Face Write Token: ").strip()

    api = HfApi(token=token)

    if not args.hardware_only:
        print(f"[*] Uploading files from '{DEPLOY_DIR}' to Space '{args.repo_id}'...")
        commit_info = api.upload_folder(
            folder_path=DEPLOY_DIR,
            repo_id=args.repo_id,
            repo_type="space",
            commit_message=args.message,
            ignore_patterns=["__pycache__/*", "*.pyc", "*.DS_Store", ".cache/*"],
            delete_patterns=["*"] if args.clean else None,
            token=token
        )
        print(f"[+] Upload committed successfully! Commit: {commit_info.commit_id[:7] if hasattr(commit_info, 'commit_id') else 'OK'}")

    if args.hardware:
        print(f"[*] Switching Space '{args.repo_id}' hardware to '{args.hardware}'...")
        runtime = api.request_space_hardware(
            repo_id=args.repo_id,
            hardware=SpaceHardware(args.hardware),
            token=token
        )
        print(f"[+] Hardware requested: {runtime.requested_hardware} (Stage: {runtime.stage})")

    print(f" Space URL: https://huggingface.co/spaces/{args.repo_id}")

if __name__ == "__main__":
    main()
