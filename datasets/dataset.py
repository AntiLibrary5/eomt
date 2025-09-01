# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
# ---------------------------------------------------------------


import re
import zipfile
from pathlib import Path
from typing import Callable, Optional
from typing import Tuple
import torch
from PIL import Image
from torch.utils.data import get_worker_info
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        zip_path: Path,
        img_suffix: str,
        target_parser: Callable,
        check_empty_targets: bool,
        transforms: Optional[Callable] = None,
        target_suffix: str = None,
        img_stem_suffix: str = "",
        target_stem_suffix: str = "",
        target_zip_path: Optional[Path] = None,
        img_folder_path_in_zip: Path = Path("./"),
        target_folder_path_in_zip: Path = Path("./"),
    ):
        self.zip_path = zip_path
        self.target_parser = target_parser
        self.transforms = transforms
        self.target_zip_path = target_zip_path
        self.target_folder_path_in_zip = target_folder_path_in_zip

        self.zip = None
        self.target_zip = None
        img_zip, target_zip = self._load_zips()

        self.imgs = []
        self.targets = []

        target_zip_filenames = target_zip.namelist()

        for img_info in sorted(img_zip.infolist(), key=self._sort_key):
            if not self.valid_member(
                img_info, img_folder_path_in_zip, img_stem_suffix, img_suffix
            ):
                continue

            img_path = Path(img_info.filename)
            rel_path = img_path.relative_to(img_folder_path_in_zip)
            target_parent = target_folder_path_in_zip / rel_path.parent
            target_stem = rel_path.stem.replace(img_stem_suffix, target_stem_suffix)

            target_filename = (
                target_parent / f"{target_stem}{target_suffix}"
            ).as_posix()

            if target_filename not in target_zip_filenames:
                continue

            if check_empty_targets:
                with target_zip.open(target_filename) as target_file:
                    min_val, max_val = Image.open(target_file).getextrema()
                    if min_val == max_val:
                        continue

            self.imgs.append(img_path.as_posix())
            self.targets.append(target_filename)

    def __getitem__(self, index: int):
        img_zip, target_zip = self._load_zips()

        with img_zip.open(self.imgs[index]) as img:
            img = tv_tensors.Image(Image.open(img).convert("RGB"))

        with target_zip.open(self.targets[index]) as target_file:
            target = tv_tensors.Mask(Image.open(target_file), dtype=torch.long)

        if img.shape[-2:] != target.shape[-2:]:
            target = F.resize(
                target,
                list(img.shape[-2:]),
                interpolation=F.InterpolationMode.NEAREST,
            )

        masks, labels, is_crowd = self.target_parser(target=[target])

        target = {
            "masks": tv_tensors.Mask(torch.stack(masks)),
            "labels": torch.tensor(labels),
            "is_crowd": torch.tensor(is_crowd),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def _load_zips(
        self,
    ) -> Tuple[zipfile.ZipFile, zipfile.ZipFile]:
        worker = get_worker_info()
        worker = worker.id if worker else None

        if self.zip is None:
            self.zip = {}
        if self.target_zip is None:
            self.target_zip = {}

        if worker not in self.zip:
            self.zip[worker] = zipfile.ZipFile(self.zip_path)
        if worker not in self.target_zip:
            if self.target_zip_path:
                self.target_zip[worker] = zipfile.ZipFile(self.target_zip_path)
            else:
                self.target_zip[worker] = self.zip[worker]

        return (
            self.zip[worker],
            self.target_zip[worker],
        )

    @staticmethod
    def _sort_key(m: zipfile.ZipInfo):
        match = re.search(r"\d+", m.filename)

        return (int(match.group()) if match else float("inf"), m.filename)

    @staticmethod
    def valid_member(
        img_info: zipfile.ZipInfo,
        img_folder_path_in_zip: Path,
        img_stem_suffix: str,
        img_suffix: str,
    ):
        return (
            Path(img_info.filename).is_relative_to(img_folder_path_in_zip)
            and img_info.filename.endswith(img_stem_suffix + img_suffix)
            and not img_info.is_dir()
        )

    def __len__(self):
        return len(self.imgs)

    def close(self):
        if self.zip is not None:
            for item in self.zip.values():
                item.close()
            self.zip = None

        if self.target_zip is not None:
            for item in self.target_zip.values():
                item.close()
            self.target_zip = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["zip"] = None
        state["target_zip"] = None
        return state
