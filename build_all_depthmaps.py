from pathlib import Path
from DepthMapGenerator import DepthMapGenerator
import traceback


DATASET_ROOT = Path("/content/Sampled_Dataset")

def collect_all_rgb_images(dataset_root: Path):
    cam_lidar_root = dataset_root / "interval5_CAM_LIDAR"
    rgb_images = []

    for sequence_dir in cam_lidar_root.iterdir():
        cam_dir = sequence_dir / "interval5_CAM"
        if not cam_dir.exists():
            continue

        for img_path in cam_dir.glob("*.jpg"):            
            relative_path = img_path.relative_to(cam_lidar_root)
            rgb_images.append(relative_path)

    return sorted(rgb_images)


def main():
    print("=" * 70)
    print("Depth Map Generation")
    print(f"Dataset root: {DATASET_ROOT.resolve()}")
    generator = DepthMapGenerator(
        dataset_root=str(DATASET_ROOT),
        visual=False  
    )
    rgb_images = collect_all_rgb_images(DATASET_ROOT)
    print(f"Found {len(rgb_images)} RGB images\n")

    success = 0
    failed = 0
    for i, relative_path in enumerate(rgb_images, 1):
        try:
            print(f"[{i}/{len(rgb_images)}] ▶ Processing: {relative_path}")
            generator.generate_depth(
                relative_path=str(relative_path),
                save=True
            )
            success += 1

        except Exception as e:
            failed += 1
            print(f" Error: {relative_path}")
            print(e)
            traceback.print_exc()
            print("-" * 60)

    print("\n" + "=" * 70)
    print("Completed")
    print(f"Success : {success}")
    print(f"Failed : {failed}")


if __name__ == "__main__":
    main()
