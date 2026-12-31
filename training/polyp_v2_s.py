import os

from yolox.exp import Exp as Base


class Exp(Base):
    """Smartphone polyp detector v2 — first training run.

    Unified COCO pool built by scripts/prepare_datasets.py from
    Kvasir-SEG + CVC-ClinicDB + Li 2021 (keep frames) + LDPolypVideo
    + PolypGen C1-C4. Val/test are group-disjoint (video/scene/center).

    Runs on GPU0 only (GPU1 serves llama.cpp — never touch it).
    """

    def __init__(self):
        super().__init__()
        self.depth, self.width = 0.33, 0.50
        self.num_classes = 1
        self.exp_name = "polyp_v2_s"
        self.output_dir = os.environ.get(
            "POLYP_OUT", "/mnt/wd4t/smartphone-polyp-detector/work/train"
        )
        self.data_dir = os.environ.get(
            "POLYP_COCO", "/mnt/wd4t/smartphone-polyp-detector/work/coco_full"
        )
        self.train_ann = "train.json"   # YOLOX prepends "annotations/"
        self.val_ann = "val.json"
        self.test_ann = "test.json"

        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.max_epoch = 40
        self.no_aug_epochs = 10
        self.warmup_epochs = 3
        self.eval_interval = 5
        self.data_num_workers = 8
        self.print_interval = 50
        self.flipud = 0
        self.degrees = 15.0
        self.save_history_ckpt = False
        self.seed = None

    def get_dataset(self, cache=False, cache_type="ram"):
        from yolox.data import COCODataset, TrainTransform

        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name="train",
            img_size=self.input_size,
            preproc=TrainTransform(max_labels=50, flip_prob=self.flip_prob,
                                   hsv_prob=self.hsv_prob),
            cache=cache, cache_type=cache_type,
        )

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset, ValTransform

        testdev = kwargs.get("testdev", False)
        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.test_ann if testdev else self.val_ann,
            name="test" if testdev else "val",
            img_size=self.test_size,
            preproc=ValTransform(legacy=False),
        )
