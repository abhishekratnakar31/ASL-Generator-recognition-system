"""One-command deployment script to upload SignPulse to Hugging Face Spaces."""

from huggingface_hub import HfApi

REPO_ID = "abhishek312004/signpulse-asl"

IGNORE_PATTERNS = [
    ".git/**",
    ".venv/**",
    "notebooks/**",
    "notebooks_voxel51_wlasl100/**",
    "models/cohorts/**",
    "models/checkpoints/**",
    "results/**",
    "data/**",
    "**/__pycache__/**",
    "*.pyc",
    "*.npy",
    "*.npz",
    "data/**/*.mp4",
    ".DS_Store",
]


def main() -> None:
    print(f"Uploading SignPulse to Hugging Face Space: {REPO_ID} ...")
    api = HfApi()
    api.upload_folder(
        folder_path=".",
        repo_id=REPO_ID,
        repo_type="space",
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="Deploy original SignPulse Web UI to Hugging Face Spaces",
    )
    print("Upload complete! Check your Space at:")
    print(f"https://huggingface.co/spaces/{REPO_ID}")


if __name__ == "__main__":
    main()
