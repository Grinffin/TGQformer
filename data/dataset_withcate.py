import os
from torch.utils.data import Dataset
from PIL import Image
import requests
import io
import random
import json
from io import BytesIO
import logging

logger = logging.getLogger(__name__)

class MyDataset_with_cate(Dataset):
    """
    Adapted to read TSV produced by `get_i2i_pair.py` (tab-separated).

    Expected columns (tab-separated):
      left_sku_title, left_sku_brand, left_sku_cate1, left_sku_cate2, left_sku_cate3, left_sku_img_url,
      right_sku_title, right_sku_brand, right_sku_cate1, right_sku_cate2, right_sku_cate3, right_sku_img_url

    Image paths in *_img_url are expected to be local absolute paths produced by the downloader.
    If an image path is missing, `exist_image_dir` will be used as a fallback directory to look up by filename.
    """

    def __init__(self, dataset_path, exist_image_dir=None, max_samples=None, text_only=False):
        self.left_info_list = []
        self.right_info_list = []
        self.domain_list = []
        self.exist_image_dir = exist_image_dir
        self.text_only = text_only
        self.cate1_set = set()
        self.cate2_set = set()
        self.cate3_set = set()
        self.brand_set = set()

        paths = dataset_path if isinstance(dataset_path, list) else [dataset_path]
        logger.info(f"Loading dataset from {paths}")
        import csv
        count = 0
        for path in paths:
            domain = os.path.basename(path)
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f, delimiter='\t')
                    for row in reader:
                        if max_samples is not None and count >= max_samples:
                            break
                        # Normalize keys for both left and right
                        left = {
                            'sku_name': row.get('left_sku_title', '').strip(),
                            'brand_name': row.get('left_sku_brand', '').strip(),
                            'cate1': row.get('left_sku_cate1', '').strip(),
                            'cate2': row.get('left_sku_cate2', '').strip(),
                            'cate3': row.get('left_sku_cate3', '').strip(),
                            'img_path': row.get('left_sku_img_url', '').strip(),
                        }
                        right = {
                            'sku_name': row.get('right_sku_title', '').strip(),
                            'brand_name': row.get('right_sku_brand', '').strip(),
                            'cate1': row.get('right_sku_cate1', '').strip(),
                            'cate2': row.get('right_sku_cate2', '').strip(),
                            'cate3': row.get('right_sku_cate3', '').strip(),
                            'img_path': row.get('right_sku_img_url', '').strip(),
                        }

                        # collect category/brand vocab
                        for side in (left, right):
                            if side['cate1']:
                                self.cate1_set.add(side['cate1'])
                            if side['cate2']:
                                self.cate2_set.add(side['cate2'])
                            if side['cate3']:
                                self.cate3_set.add(side['cate3'])
                            if side['brand_name']:
                                self.brand_set.add(side['brand_name'])

                        self.left_info_list.append(left)
                        self.right_info_list.append(right)
                        self.domain_list.append(domain)
                        count += 1
            except FileNotFoundError:
                logger.warning("Dataset file not found: %s", path)

        self.cate3_list = sorted(list(self.cate3_set))
        self.cate32id = {cate3: idx for idx, cate3 in enumerate(self.cate3_list)}
        logger.info(f"Found {len(self.cate3_set)} unique cate3 entries")
        self.cate2_list = sorted(list(self.cate2_set))
        self.cate22id = {cate2: idx for idx, cate2 in enumerate(self.cate2_list)}
        logger.info(f"Found {len(self.cate2_set)} unique cate2 entries")
        self.cate1_list = sorted(list(self.cate1_set))
        self.cate12id = {cate1: idx for idx, cate1 in enumerate(self.cate1_list)}
        logger.info(f"Found {len(self.cate1_set)} unique cate1 entries")
        self.brand_list = sorted(list(self.brand_set))
        self.brand2id = {brand: idx for idx, brand in enumerate(self.brand_list)}
        logger.info(f"Found {len(self.brand_set)} unique brand entries")
        
    
    def __len__(self):
        return len(self.left_info_list)

    def parse_info(self, info_dict):
        """Parse a normalized info dict with keys: sku_name, brand_name, cate1, cate2, cate3, img_path

        Returns a dict containing text fields, ids and loaded PIL image (or None if text_only).
        """
        sku_name = info_dict.get('sku_name', '')
        brand_name = info_dict.get('brand_name', '')
        cate1 = info_dict.get('cate1', '')
        cate2 = info_dict.get('cate2', '')
        cate3 = info_dict.get('cate3', '')
        img_path_raw = info_dict.get('img_path', '')

        img_pil = None
        img_path_final = img_path_raw

        # Determine sku id from image filename if possible
        sku_id = None
        try:
            if img_path_raw:
                sku_id = os.path.splitext(os.path.basename(img_path_raw))[0]
        except Exception:
            sku_id = None

        if self.text_only:
            img_pil = None
        else:
            # Try direct path first (often absolute)
            if img_path_raw and os.path.exists(img_path_raw):
                try:
                    img_pil = Image.open(img_path_raw).convert('RGB')
                    img_path_final = os.path.abspath(img_path_raw)
                except Exception as e:
                    logger.warning("Failed to open image %s: %s", img_path_raw, e)

            # Fallback: try exist_image_dir(s) joined with basename
            if img_pil is None and self.exist_image_dir:
                img_dirs = self.exist_image_dir if isinstance(self.exist_image_dir, list) else [self.exist_image_dir]
                basename = os.path.basename(img_path_raw)
                for d in img_dirs:
                    cand = os.path.join(d, basename)
                    if os.path.exists(cand):
                        try:
                            img_pil = Image.open(cand).convert('RGB')
                            img_path_final = os.path.abspath(cand)
                            break
                        except Exception as e:
                            logger.warning("Failed to open fallback image %s: %s", cand, e)

            if img_pil is None:
                logger.debug("Image not found or failed to load for %s", img_path_raw)

        text = (
            f"Product name: {sku_name}; "
            f"Brand: {brand_name}; "
            f"Category1: {cate1}; "
            f"Category2: {cate2}; "
            f"Category3: {cate3}."
        )

        cate3_id = self.cate32id.get(cate3, -1)
        cate2_id = self.cate22id.get(cate2, -1)
        cate1_id = self.cate12id.get(cate1, -1)
        brand_id = self.brand2id.get(brand_name, -1)

        return {
            'text': text,
            'sku_id': sku_id or '',
            'sku_name': sku_name,
            'brand_name': brand_name,
            'brand_id': brand_id,
            'cate1': cate1,
            'cate2': cate2,
            'cate3': cate3,
            'cate1_id': cate1_id,
            'cate2_id': cate2_id,
            'cate3_id': cate3_id,
            'img_path': img_path_final,
            'img': img_pil,
        }

    def __getitem__(self, idx):
        left_info = self.left_info_list[idx]
        right_info = self.right_info_list[idx]
        domain = self.domain_list[idx]

        left = self.parse_info(left_info)
        right = self.parse_info(right_info)

        if (left['img'] is None or right['img'] is None) and not self.text_only:
            return None
        return {'left': left, 'right': right, 'domain': domain}

    def get_dict(self):
        return {        
            "cate12id": self.cate12id,
            "cate22id": self.cate22id,
            "cate32id": self.cate32id,
        }


def collate_fn_with_cate(batch, processor=None, text_only=False):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    while len(batch) < 12:
        batch.append(random.choice(batch))
    left_fields = {k: [item["left"][k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "brand_id", "cate1", "cate2", "cate3", "cate1_id", "cate2_id", "cate3_id"]}
    right_fields = {k: [item["right"][k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "brand_id", "cate1", "cate2", "cate3", "cate1_id", "cate2_id", "cate3_id"]}
    domain = [item["domain"] for item in batch]
    left_imgs = [item["left"]["img"] for item in batch]
    right_imgs = [item["right"]["img"] for item in batch]
    left_img_inputs = None
    right_img_inputs = None
    if text_only == False:
        if processor is not None:
            left_img_inputs = processor(images=left_imgs, return_tensors="pt")
            right_img_inputs = processor(images=right_imgs, return_tensors="pt")
        else:
            left_img_inputs = left_imgs
            right_img_inputs = right_imgs
    return {
        "left_text_fields": left_fields,
        "right_text_fields": right_fields,
        "left_image_inputs": left_img_inputs,
        "right_image_inputs": right_img_inputs,
        "domain": domain
    }


def my_collate_fn_with_cate(batch, processor=None, text_only=False):
    return collate_fn_with_cate(batch, processor=processor, text_only=text_only)



class EvalDataset_with_cate(Dataset):
    """
    Evaluation dataset that supports two modes:
      - mode='gallery': reads a gallery TSV (columns: sku_id, sku_title, sku_brand, sku_cate1, sku_cate2, sku_cate3, sku_img_url)
      - mode='pairs'  : reads a pairs TSV (columns like left_sku_title,..., right_sku_title,... as produced by get_i2i_test.py)

    The dataset returns items compatible with existing collate functions:
      - gallery mode: returns a single-item dict with keys used by `eval_collate_fn`
      - pairs mode: returns dict with 'left' and 'right' fields similar to `MyDataset_with_cate` items
    """
    def __init__(self,
                 csv_path=None,
                 sku_embed_txt_path=None,
                 mode='gallery',
                 img_base_url=None,
                 max_samples=None,
                 max_text_length=None,
                 dict=None):
        self.mode = mode
        self.max_text_length = max_text_length
        self.img_base_url = img_base_url

        if self.mode not in ('gallery', 'pairs'):
            raise ValueError("mode must be 'gallery' or 'pairs'")

        # category id maps (optional)
        self.cate12id = {}
        self.cate22id = {}
        self.cate32id = {}
        if dict is not None:
            print("dict is not None!")
            self.cate12id = dict.get('cate12id', {})
            self.cate22id = dict.get('cate22id', {})
            self.cate32id = dict.get('cate32id', {})

        import csv
        path = csv_path if csv_path is not None else sku_embed_txt_path
        if path is None:
            raise ValueError('csv_path or sku_embed_txt_path must be provided')
        if self.mode == 'gallery':
            self.items = []
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, delimiter='\t')
                for i, row in enumerate(reader):
                    if max_samples is not None and i >= max_samples:
                        break
                    sku_id = row.get('sku_id') or row.get('asin') or row.get('sku')
                    sku_title = row.get('sku_title', '').strip()
                    brand = row.get('sku_brand', '').strip()
                    cate1 = row.get('sku_cate1', '').strip()
                    cate2 = row.get('sku_cate2', '').strip()
                    cate3 = row.get('sku_cate3', '').strip()
                    img_path = row.get('sku_img_url', '').strip()
                    self.items.append({
                        'sku_id': sku_id,
                        'sku_name': sku_title,
                        'brand_name': brand,
                        'cate1': cate1,
                        'cate2': cate2,
                        'cate3': cate3,
                        'img_path': img_path,
                    })
            logger.info("EvalDataset(gallery) initialized | path=%s | num_samples=%s", path, len(self.items))
        else:
            # pairs mode
            self.pairs = []
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, delimiter='\t')
                for i, row in enumerate(reader):
                    if max_samples is not None and i >= max_samples:
                        break
                    left = {
                        'sku_name': row.get('left_sku_title', '').strip(),
                        'brand_name': row.get('left_sku_brand', '').strip(),
                        'cate1': row.get('left_sku_cate1', '').strip(),
                        'cate2': row.get('left_sku_cate2', '').strip(),
                        'cate3': row.get('left_sku_cate3', '').strip(),
                        'img_path': row.get('left_sku_img_url', '').strip(),
                    }
                    right = {
                        'sku_name': row.get('right_sku_title', '').strip(),
                        'brand_name': row.get('right_sku_brand', '').strip(),
                        'cate1': row.get('right_sku_cate1', '').strip(),
                        'cate2': row.get('right_sku_cate2', '').strip(),
                        'cate3': row.get('right_sku_cate3', '').strip(),
                        'img_path': row.get('right_sku_img_url', '').strip(),
                    }
                    # right sku id we derive from right img filename if possible
                    right_sku = os.path.splitext(os.path.basename(right['img_path']))[0] if right['img_path'] else ''
                    self.pairs.append({'left': left, 'right': right, 'right_sku': right_sku})
            logger.info("EvalDataset(pairs) initialized | path=%s | num_samples=%s", path, len(self.pairs))

    def __len__(self):
        return len(self.items) if self.mode == 'gallery' else len(self.pairs)

    def _load_image(self, img_path_raw):
        if not img_path_raw:
            return Image.new("RGB", (448, 448), (255, 255, 255)), ''
        # direct path
        if os.path.exists(img_path_raw):
            try:
                img = Image.open(img_path_raw).convert('RGB')
                return img, os.path.abspath(img_path_raw)
            except Exception as e:
                logger.warning("EvalDataset image open failed %s: %s", img_path_raw, e)
        # fallback: if img_base_url is provided and img_path_raw is relative, try to fetch
        if self.img_base_url and (not os.path.exists(img_path_raw)):
            try:
                url = self.img_base_url + img_path_raw.lstrip('/')
                image_data = BytesIO(requests.get(url).content)
                img = Image.open(image_data).convert('RGB')
                return img, url
            except Exception as e:
                logger.warning("EvalDataset download failed %s: %s", img_path_raw, e)
        # final fallback: blank image
        return Image.new("RGB", (448, 448), (255, 255, 255)), img_path_raw

    def __getitem__(self, index):
        if self.mode == 'gallery':
            item = self.items[index]
            img, img_path = self._load_image(item['img_path'])
            cate1_id = self.cate12id.get(item.get('cate1', ''), -1)
            cate2_id = self.cate22id.get(item.get('cate2', ''), -1)
            cate3_id = self.cate32id.get(item.get('cate3', ''), -1)
            text = (
                f"Product name: {item.get('sku_name','')}; "
                f"Brand: {item.get('brand_name','')}; "
                f"Category1: {item.get('cate1','')}; "
                f"Category2: {item.get('cate2','')}; "
                f"Category3: {item.get('cate3','')}."
            )
            return {
                'text': text,
                'sku_id': item.get('sku_id', ''),
                'sku_name': item.get('sku_name', ''),
                'cate1': item.get('cate1', ''),
                'cate2': item.get('cate2', ''),
                'cate3': item.get('cate3', ''),
                'cate1_id': cate1_id,
                'cate2_id': cate2_id,
                'cate3_id': cate3_id,
                'brand_name': item.get('brand_name', ''),
                'img': img,
            }
        else:
            pair = self.pairs[index]
            left = pair['left']
            right = pair['right']
            left_img, left_img_path = self._load_image(left['img_path'])
            right_img, right_img_path = self._load_image(right['img_path'])
            left_parsed = {
                'text': (
                    f"Product name: {left.get('sku_name','')}; "
                    f"Brand: {left.get('brand_name','')}; "
                    f"Category1: {left.get('cate1','')}; "
                    f"Category2: {left.get('cate2','')}; "
                    f"Category3: {left.get('cate3','')}."
                ),
                'sku_id': os.path.splitext(os.path.basename(left_img_path))[0] if left_img_path else '',
                'sku_name': left.get('sku_name',''),
                'brand_name': left.get('brand_name',''),
                'cate1': left.get('cate1',''),
                'cate2': left.get('cate2',''),
                'cate3': left.get('cate3',''),
                'cate1_id': self.cate12id.get(left.get('cate1',''), -1),
                'cate2_id': self.cate22id.get(left.get('cate2',''), -1),
                'cate3_id': self.cate32id.get(left.get('cate3',''), -1),
                'img_path': left_img_path,
                'img': left_img,
            }
            right_parsed = {
                'text': (
                    f"Product name: {right.get('sku_name','')}; "
                    f"Brand: {right.get('brand_name','')}; "
                    f"Category1: {right.get('cate1','')}; "
                    f"Category2: {right.get('cate2','')}; "
                    f"Category3: {right.get('cate3','')}."
                ),
                'sku_id': os.path.splitext(os.path.basename(right_img_path))[0] if right_img_path else pair.get('right_sku',''),
                'sku_name': right.get('sku_name',''),
                'brand_name': right.get('brand_name',''),
                'cate1': right.get('cate1',''),
                'cate2': right.get('cate2',''),
                'cate3': right.get('cate3',''),
                'cate1_id': self.cate12id.get(right.get('cate1',''), -1),
                'cate2_id': self.cate22id.get(right.get('cate2',''), -1),
                'cate3_id': self.cate32id.get(right.get('cate3',''), -1),
                'img_path': right_img_path,
                'img': right_img,
            }
            return {'left': left_parsed, 'right': right_parsed, 'right_sku': pair.get('right_sku','')}
        
        
def eval_collate_fn(batch, processor=None, text_only=False):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    item_fields = {k: [item[k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "cate1", "cate2", "cate3", "cate1_id", "cate2_id", "cate3_id"]}
    item_imgs = [item["img"] for item in batch]
    item_img_inputs = None
    if text_only==False:
        item_img_inputs = processor(images=item_imgs, return_tensors="pt")
    return {
        "item_text_fields": item_fields,
        "item_image_inputs": item_img_inputs,
    }


def my_eval_collate_fn_with_cate(batch, processor=None, text_only=False):
    return eval_collate_fn(batch, processor=processor, text_only=text_only)