from dataclasses import dataclass
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    directory: str
    train_splits: tuple[str, ...]
    eval_splits: tuple[str, ...]
    nested_scene_dirs: bool
    extensions: tuple[str, ...]
    mean: float
    std: float
    crop_size: int
    eval_crop_size: int
    seg_num: int
    train_sample_rate: int
    inference_sample_rate: int
    batch_size: int
    teacher_align_size: int
    student_align_size: int
    teacher_weights: str
    student_weights: str


DATASETS = {
    "leo": DatasetSpec(
        name="leo",
        directory="IRSatVideo-LEO",
        train_splits=("annotations/train_sequences.txt", "train_sequences.txt"),
        eval_splits=("annotations/val_sequences.txt", "val_sequences.txt"),
        nested_scene_dirs=False,
        extensions=(".png",),
        mean=72.1040267944336,
        std=12.302865028381348,
        crop_size=256,
        eval_crop_size=1024,
        seg_num=12,
        train_sample_rate=5,
        inference_sample_rate=1,
        batch_size=6,
        teacher_align_size=32,
        student_align_size=32,
        teacher_weights="teacher_LEO.pth",
        student_weights="student_LEO.pth",
    ),
    "mirsdt": DatasetSpec(
        name="mirsdt",
        directory="NUDT-MIRSDT-HiNo",
        train_splits=("train.txt", "annotations/train.txt"),
        eval_splits=("test.txt", "annotations/test.txt"),
        nested_scene_dirs=True,
        extensions=(".png", ".jpg", ".bmp"),
        mean=105.4025,
        std=26.6452,
        crop_size=256,
        eval_crop_size=256,
        seg_num=12,
        train_sample_rate=2,
        inference_sample_rate=1,
        batch_size=6,
        teacher_align_size=32,
        student_align_size=32,
        teacher_weights="teacher_MIRSDT.pth",
        student_weights="student_MIRSDT.pth",
    ),
    "tsirmt": DatasetSpec(
        name="tsirmt",
        directory="TSIRMT",
        train_splits=("ImageSets/train_new.txt", "train_new.txt"),
        eval_splits=("ImageSets/val_new.txt", "val_new.txt"),
        nested_scene_dirs=False,
        extensions=(".png",),
        mean=94.981221,
        std=52.279780,
        crop_size=128,
        eval_crop_size=256,
        seg_num=1,
        train_sample_rate=2,
        inference_sample_rate=1,
        batch_size=6,
        teacher_align_size=8,
        student_align_size=8,
        teacher_weights="teacher_TSIRMT.pth",
        student_weights="student_TSIRMT.pth",
    ),
}


ALIASES = {"mirst": "mirsdt", "nudt-mirsdt-hino": "mirsdt"}


def dataset_names():
    return tuple(DATASETS)


def get_dataset_spec(name):
    key = ALIASES.get(name.lower(), name.lower())
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {', '.join(DATASETS)}")
    return DATASETS[key]


def resolve_data_dir(dataset, data_dir=None, data_root=None):
    if data_dir:
        return str(Path(data_dir).expanduser())
    if data_root:
        return str(Path(data_root).expanduser() / dataset.directory)
    raise ValueError("Provide --data_dir or --data_root (the parent of all three datasets).")


def resolve_weight_path(dataset, role, weight_path=None):
    if weight_path:
        return str(Path(weight_path).expanduser())
    filename = dataset.teacher_weights if role == "teacher" else dataset.student_weights
    return str(RELEASE_ROOT / "weights" / filename)


def build_teacher_dataset(
    dataset, root_dir, mode, time_steps, crop_size, sample_rate=None, stride=1
):
    from utils.teacher_dataset import TeacherSequenceDataset

    return TeacherSequenceDataset(
        dataset=dataset,
        root_dir=root_dir,
        mode=mode,
        time_steps=time_steps,
        crop_size=crop_size,
        sample_rate=sample_rate,
        stride=stride,
    )


def build_student_stream_dataset(dataset, root_dir, align_size=None):
    from utils.student_stream_dataset import StudentStreamDataset

    return StudentStreamDataset(
        dataset=dataset,
        root_dir=root_dir,
        align_size=align_size,
    )


def apply_training_defaults(args, role):
    spec = get_dataset_spec(args.dataset)
    args.dataset = spec.name
    args.data_dir = resolve_data_dir(spec, args.data_dir, args.data_root)
    args.crop_size = spec.crop_size if args.crop_size is None else args.crop_size
    args.seg_num = spec.seg_num if args.seg_num is None else args.seg_num
    args.sample_rate = (
        spec.train_sample_rate if args.sample_rate is None else args.sample_rate
    )
    args.epochs = (40 if role == "teacher" else 120) if args.epochs is None else args.epochs
    args.batch_size = spec.batch_size if args.batch_size is None else args.batch_size
    args.save_dir = args.save_dir or str(RELEASE_ROOT / "outputs" / spec.name / f"{role}_training")
    if role == "student":
        args.teacher_ckpt = resolve_weight_path(spec, "teacher", args.teacher_ckpt)
    return args
