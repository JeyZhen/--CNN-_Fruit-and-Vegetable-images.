# 用重训后的模型复测两张真实照片
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, ".")
from models.infer import Predictor

PHOTOS = [
    ("红苹果照片", r"d:\深度学习应用项目作业\水果照片\微信图片_20261206215557_23_1797.jpg"),
    ("猕猴桃照片", r"c:\Users\wzj07\AppData\Roaming\Trae CN\User\workspaceStorage\0e8d202015f505ef84135b3545ad34cf\paste-files\2dfb9a1b-0ef2-445b-b610-33efd61fb832_image.png"),
]

p1 = Predictor("cnn", Path("models/custom_cnn_best.pth"), Path("data/candidates/features_cnn.pkl"))
p2 = Predictor("resnet18", Path("models/resnet18_best.pth"), Path("data/candidates/features_resnet18.pkl"))

for name, path in PHOTOS:
    fp = Path(path)
    if not fp.exists():
        print(f"{name}: 文件不存在 {path}")
        continue
    img = Image.open(fp)
    for tag, p in [("CNN", p1), ("ResNet18", p2)]:
        r = p.predict(img)
        print(f"{name} [{tag}] accepted={r['accepted']} label={r['label']} conf={r['confidence']:.3f} sim={r['max_sim']:.3f} reason={r['reject_reason']}")
        print(f"    top3={r['top3']}")
