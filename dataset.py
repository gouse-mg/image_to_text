import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
# import torchvision.transforms as T
import numpy as np
import re
import sentencepiece as spm


class TextPipeline:
    def __init__(self, sp_model_path, max_len):
        self.max_len = max_len
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_model_path)

    def normalize(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9 ]+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text):
      text = self.normalize(text)

      # get ids from sentencepiece
      tokens = self.sp.encode(text, out_type=int)

      # if longer, truncate
      if len(tokens) > self.max_len:
          tokens = tokens[:self.max_len]

      # if shorter, pad
      elif len(tokens) < self.max_len:
          tokens = tokens + [0] * (self.max_len - len(tokens))

      return tokens


class CustomDataset(Dataset):
    def __init__(self, data_path,percent,text_pipeline):
        df = pd.read_csv(data_path)                 # original
        n = int(len(df) * (percent / 100))          # percent of data
        self.data = df.iloc[:n]   
        self.text_pipeline = text_pipeline

    def make_ip_op_pair(self,sentence):
        ip_sentence = [1] + sentence[:-1]
        op_sentence = sentence
        return [ip_sentence, op_sentence]
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx].image_path
        caption = self.data.iloc[idx].caption
        path = "/content/drive/MyDrive/Images/Images"
        image_path = image_path[7:]
        image_path = path+"/"+image_path
        # read and convert this image
        sentence = self.text_pipeline.encode(caption)
        image = Image.open(image_path).convert("RGB")
        image = image.resize((128, 128))  # resize manually if needed
        image = np.array(image, dtype=np.float32) / 255.0  # [H, W, C] in [0,1]
        image = torch.from_numpy(image).permute(2, 0, 1)
        # image = self.transform(image)  # -> [C,128,128]

        pairs = self.make_ip_op_pair(sentence)
        B = len(pairs)
        # print(caption)
        pairs = torch.tensor(pairs).unsqueeze(0)
        ips = pairs[:, 0]
        ops = pairs[:, 1]

        # image = image.unsqueeze(0).repeat(B, 1, 1, 1)

        return  {'image': image, 'ips': ips, 'ops': ops}

def load_dataset(data_path,percent):
    text_pipeline = TextPipeline("bpe.model", max_len=20)
    dataset = CustomDataset(data_path,10,text_pipeline)
    return dataset




