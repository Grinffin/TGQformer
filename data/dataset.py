import os
from torch.utils.data import Dataset
from PIL import Image
import random
import json
import requests
from io import BytesIO
import logging

logger = logging.getLogger(__name__)

### evaluation/test dataset ###

class EvalDataset(Dataset):
    def __init__(self,
                 sku_embed_txt_path,
                 img_base_url='http://img10.360buyimg.local/imgzone/',
                 max_samples=None,
                 max_text_length=None,
                 dict=None):
        self.sku_id_list = []
        self.sku_info_dict = {}
        self.sku_img_path_dict = {}
        self.img_base_url = img_base_url
        self.max_text_length = max_text_length
        
        # Read SKU information
        with open(sku_embed_txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                if max_samples is not None and len(self.sku_id_list) >= max_samples:
                    break
                if line == '\n':
                    continue
                line = line.strip()
                sku_id, sku_info, sku_img_path, _, _, _ = line.split('\x01')
                self.sku_id_list.append(sku_id)
                self.sku_info_dict[sku_id] = sku_info
                self.sku_img_path_dict[sku_id] = sku_img_path
        logger.info("EvalDataset initialized | path=%s | num_samples=%s", sku_embed_txt_path, len(self.sku_id_list))
        # Collect all cate1, cate2, cate3 entries
        cate1_set = set()
        cate2_set = set()
        cate3_set = set()

        self.cate12id = dict["cate12id"]
        self.cate22id = dict["cate22id"]
        self.cate32id = dict["cate32id"]
        
    def __len__(self):
        return len(self.sku_id_list)

    def get_img_from_url(self, url):
        headers = {'authorization': 'omni_embed',}

        image_data = BytesIO(requests.get(url, headers = headers).content)
        image_pil = Image.open(image_data).convert('RGB')

        return image_pil

    def __getitem__(self, index):
        sku_id = self.sku_id_list[index]
        sku_info = self.sku_info_dict[sku_id]
        img_path = self.sku_img_path_dict[sku_id]
        
        # 解析 info
        kv_pairs = [kv.split(":", 1) for kv in sku_info.split(",") if ":" in kv]
        info_dict = {k.strip(): v.strip() for k, v in kv_pairs}
        sku_name  = info_dict.get("title", "")
        cate1     = info_dict.get("category1", "")
        cate2     = info_dict.get("category2", "")
        cate3     = info_dict.get("category3", "")
        brandname = info_dict.get("brand", "")
        cate1_id = self.cate12id.get(cate1, -1)
        cate2_id = self.cate22id.get(cate2, -1)
        cate3_id = self.cate32id.get(cate3, -1)
        text = (
            f"Product name: {sku_name}; "
            f"Brand: {brandname}; "
            f"Category1: {cate1}; "
            f"Category2: {cate2}; "
            f"Category3: {cate3}."
        )
        # 处理图片
        try:
            if img_path and img_path[0] == '/':
                img_path = img_path[1:]
            img_url_final = self.img_base_url + img_path.strip()
            img_pil = self.get_img_from_url(img_url_final)

        except Exception as e:
            # Return a blank image on failure
            img_pil = Image.new("RGB", (448, 448), (255, 255, 255))
            logger.warning("EvalDataset failed to load image, using blank | sku_id=%s | url=%s | err=%s", sku_id, img_path, e)
        
        # Return dict, extendable as needed
        return {
            'text': text,
            'sku_id': sku_id,
            'sku_name': sku_name,
            'cate1': cate1,
            'cate2': cate2,
            'cate3': cate3,
            'cate1_id': cate1_id,
            'cate2_id': cate2_id,
            'cate3_id': cate3_id,
            'brand_name': brandname,
            'img': img_pil,
        }
        
        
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


def my_eval_collate_fn(batch, processor=None, text_only=False):
    return eval_collate_fn(batch, processor=processor, text_only=text_only)

def mllm_eval_collate_fn(batch, text_only=False):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    item_fields = {k: [item[k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "cate1", "cate2", "cate3"]}
    item_imgs = [item["img"] for item in batch]

    return {
        "item_text_fields": item_fields,
        "item_image_inputs": item_imgs,
    }

#### training dataset ####

class MyDataset(Dataset):
    def __init__(self, dataset_path, exist_image_dir, max_samples=None, text_only=False, max_text_length=None):
        self.left_info_list = []
        self.right_info_list = []
        self.exist_image_dir = exist_image_dir
        self.text_only = text_only
        self.max_text_length = max_text_length

        with open(dataset_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_samples is not None and i >= max_samples:
                    break
                obj = json.loads(line)
                self.left_info_list.append(obj['left_info'])
                self.right_info_list.append(obj['right_info'])
        logger.info("MyDataset initialized | path=%s | num_samples=%s", dataset_path, len(self.left_info_list))

    def __len__(self):
        return len(self.left_info_list)

    def parse_info(self, info):
        fields = info.split('###')
        if len(fields) != 7:
            logger.error("Sample parse failed | fields=%s | expected=7 | original=%s", len(fields), info)
            raise ValueError(f"Incorrect number of fields, expected 7, got {len(fields)}: {info}")
        sku, sku_name, brand_name, cate1, cate2, cate3, pic_path = fields
        # if len(sku_name) > 50: 
        #     sku_name = sku_name[:50]
        img_path = os.path.join(self.exist_image_dir, pic_path)
        if self.text_only:
            img_pil = None
        else:
            # Load image with error handling
            try:
                img_pil = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"Failed to load image: {img_path}, error: {e}")
                img_pil = None
        text = (
            f"Product name: {sku_name}; "
            f"Brand: {brand_name}; "
            f"Category1: {cate1}; "
            f"Category2: {cate2}; "
            f"Category3: {cate3}."
        )
        
        # Truncate text if exceeds max length
        if self.max_text_length is not None and len(text) > self.max_text_length:
            text = text[:self.max_text_length]
        return {
            "text": text,
            "sku_id": sku,
            "sku_name": sku_name,
            "brand_name": brand_name,
            "cate1": cate1,
            "cate2": cate2,
            "cate3": cate3,
            "img_path": img_path,
            "img": img_pil
        }

    def __getitem__(self, idx):
        left_info = self.left_info_list[idx]
        right_info = self.right_info_list[idx]

        left = self.parse_info(left_info)
        right = self.parse_info(right_info)

        if (left["img"] is None or right["img"] is None) and self.text_only==False:
            return None
        return {"left": left, "right": right}


def collate_fn(batch, processor=None, text_only=False, model=None):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    while len(batch) < 16:
        batch.append(random.choice(batch))
    left_fields = {k: [item["left"][k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "cate1", "cate2", "cate3"]}
    right_fields = {k: [item["right"][k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "cate1", "cate2", "cate3"]}
    left_imgs = [item["left"]["img"] for item in batch]
    right_imgs = [item["right"]["img"] for item in batch]
    # llavamlp/llavalinear, 224*224, 8卡32bs
    # if model == "llavamlp" or model == "llavalinear":
    #     left_imgs = [img.resize((224, 224)) for img in left_imgs]
    #     right_imgs = [img.resize((224, 224)) for img in right_imgs]

    left_img_inputs = None
    right_img_inputs = None
    if text_only==False:
        left_img_inputs = processor(images=left_imgs, return_tensors="pt")
        right_img_inputs = processor(images=right_imgs, return_tensors="pt")
        # inputs1.pixel_values[0]
    return {
        "left_text_fields": left_fields,
        "right_text_fields": right_fields,
        "left_image_inputs": left_img_inputs,
        "right_image_inputs": right_img_inputs,
    }


def my_collate_fn(batch, processor=None, text_only=False, model=None):
    return collate_fn(batch, processor=processor, text_only=text_only, model=model)

def mllm_collate_fn(batch, text_only=False):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    while len(batch) < 16:
        batch.append(random.choice(batch))
    left_fields = {k: [item["left"][k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "cate1", "cate2", "cate3"]}
    right_fields = {k: [item["right"][k] for item in batch] for k in ["text", "sku_id", "sku_name", "brand_name", "cate1", "cate2", "cate3"]}
    left_imgs = [item["left"]["img"] for item in batch]
    right_imgs = [item["right"]["img"] for item in batch]

    return {
        "left_text_fields": left_fields,
        "right_text_fields": right_fields,
        "left_image_inputs": left_imgs,
        "right_image_inputs": right_imgs,
    }