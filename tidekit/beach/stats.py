'''Local CTC harvest reader and separate, 06:00-reset beach ledger.'''
import json
import os
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

import cv2 as cv
import numpy as np

from tidekit.core.clock import server_day_key
from tidekit.core.runtime import RESOURCE, ROOT
from tidekit.vision.ort_ctypes import create_ort_session


class Product(NamedTuple):
    name: str
    rank: int
    price: int


# From creature_spawn_matrix: ID_TYPE_BEACH and ID_TYPE_BEACHCOMB_CREATURE.
BY_ID = {
    42014: Product('贝壳', 0, 0),
    42015: Product('贝壳', 0, 0),
    42016: Product('贝壳', 0, 0),
    42017: Product('珊瑚枝', 0, 0),
    42018: Product('珊瑚枝', 0, 0),
    43001: Product('豆形拳蟹', 2, 60),
    43004: Product('螯龙虾', 2, 60),
    43005: Product('锦绣龙虾', 3, 277),
    43007: Product('寄居蟹', 0, 25),
    43011: Product('虎纹对虾', 0, 22),
    43014: Product('海胆', 0, 24),
    43016: Product('医生虾', 2, 59),
    43017: Product('正直爱洁蟹', 0, 26),
    43018: Product('心鸟蛤', 2, 64),
    43020: Product('裸掌盾牌蟹', 2, 60),
    43023: Product('蓝礼服海胆', 2, 58),
    43024: Product('皮皮虾', 0, 25),
    43025: Product('绿海胆', 2, 60),
    43026: Product('红斑新岩瓷蟹', 3, 203),
    43027: Product('杂色龙虾', 3, 220),
    43029: Product('珠贝', 0, 25),
    43030: Product('海神后海螯虾', 3, 263),
    43031: Product('蜜蜂虾', 2, 51),
    43032: Product('火焰海胆', 3, 214),
    43033: Product('蓝巨海菊蛤', 3, 225),
    43034: Product('密刺盲龙虾', 3, 220),
    43035: Product('深海珊瑚蟹', 3, 250),
    43036: Product('胜利黎明蟹', 0, 22),
    43037: Product('红纹寄居蟹', 2, 61),
    43038: Product('六腕辐射海星', 2, 56),
    43039: Product('糖果条纹虾', 2, 57),
    43040: Product('彩虹螳螂虾', 3, 217),
    43041: Product('青蟹', 0, 20),
    43042: Product('海燕海星', 0, 23),
    43043: Product('美人虾', 2, 60),
    43044: Product('汉堡贝', 3, 220),
    43052: Product('红石蟹', 2, 69),
    43053: Product('玫瑰龙虾', 2, 51),
    43054: Product('紫海扇蛤', 2, 60),
    43055: Product('天使红虾', 2, 68),
    43056: Product('海葵岩虾', 2, 60),
    43057: Product('机械虾', 2, 70),
    43058: Product('女神鸟尾蛤', 3, 194),
    43059: Product('斑马螳螂虾', 3, 203),
    43060: Product('扁趾寄居蟹', 2, 60),
    43061: Product('太阳海星', 2, 60),
    43062: Product('波纹龙虾', 0, 29),
    43063: Product('密毛龙虾', 3, 213),
    43064: Product('招潮蟹', 3, 224),
    43065: Product('梭子蟹', 0, 28),
    43066: Product('雀尾螳螂虾', 3, 171),
    43067: Product('盘鲍', 0, 24),
    43068: Product('海仙人掌', 2, 52),
    43069: Product('水晶蟹', 2, 68),
    43070: Product('掌头海葵', 0, 25),
    43072: Product('秀丽硬壳寄居蟹', 2, 60),
    43073: Product('油画海扇蛤', 2, 65),
    43075: Product('椰子螺', 3, 220),
    43076: Product('紫礁螯虾', 3, 173),
    43077: Product('草莓蟹', 2, 59),
    43079: Product('美味优游蟹', 0, 23),
    43080: Product('海螯虾', 2, 60),
    43083: Product('海菠萝', 0, 25),
    43085: Product('蓝龙虾', 2, 60),
    43086: Product('竹蛏', 0, 25),
    43087: Product('博比特虫', 3, 191),
    43088: Product('十三齿琴虾蛄', 2, 60),
    43089: Product('骷髅熊猫海鞘', 3, 220),
    43090: Product('红星梭子蟹', 2, 60),
    43091: Product('普通黄道蟹', 2, 60),
    43092: Product('断沟龙虾', 3, 220),
    43093: Product('绿岩龙虾', 3, 197),
    43094: Product('眼斑龙虾', 3, 228),
    43095: Product('清白招潮蟹', 2, 58),
    43096: Product('长矛龙虾', 2, 60),
    43097: Product('脊尾齿指虾蛄', 2, 65),
    43112: Product('白对虾', 0, 25),
    43113: Product('丑招潮蟹', 0, 25),
    43114: Product('斑蘑海胆', 0, 21),
    43115: Product('皇金鲍', 2, 68),
    43116: Product('拥剑梭子蟹', 2, 60),
    43117: Product('花斑箱蟹', 2, 60),
    43118: Product('拟海螯虾', 2, 59),
    43119: Product('猩猩海菊蛤', 2, 60),
    43120: Product('大王具足虫', 3, 222),
    43121: Product('肥胖秃头蟹', 3, 198),
    43133: Product('疙瘩拳蟹', 0, 25),
}
BY_NAME = {}
for ident, product in BY_ID.items():
    BY_NAME.setdefault(product.name, []).append(ident)


class HarvestReader:
    def __init__(self):
        folder = RESOURCE / 'model/ocr'
        self.keys = [''] + (folder / 'keys.txt').read_text(encoding='utf8').splitlines() + [' ']
        self.model = create_ort_session((folder / 'rec.onnx').read_bytes(), intra_op_threads=2)
        if self.model is None:
            raise RuntimeError('赶海收获 OCR 模型无法加载')
        self.last_light = self.last_read = self.last_accept = -100.
        self.previous = self.accepted = None

    def read(self, image):
        h, w = image.shape[:2]
        a = cv.resize(image, (round(w * 48 / h), 48)).astype(np.float32)
        blob = np.ascontiguousarray((a / 127.5 - 1).transpose(2, 0, 1)[None])
        seq = self.model.run(blob)[0].argmax(1)
        return ''.join(self.keys[k] for j, k in enumerate(seq)
                       if k and (not j or k != seq[j-1])).strip()

    def observe(self, crop, now):
        # 720p crop [378:450, :230]. Sample the settled line, not the sliding icon.
        if cv.countNonZero(cv.inRange(crop[22:47, 65:173], (181,)*3, (255,)*3)) < 32:
            return None
        if now - self.last_light > .32:
            self.previous = None
        self.last_light = now
        if now - self.last_read < .14:
            return None
        self.last_read = now
        text = self.read(crop[21:51, 62:210])
        if '辞' in text or text not in BY_NAME or self.has_subtitle(crop):
            self.previous = None
            return None
        prior, self.previous = self.previous, text
        if prior != text:
            return None
        repeat = self.accepted == text and now - self.last_accept < 1.6
        self.accepted, self.last_accept = text, now
        return None if repeat else text

    @staticmethod
    def has_subtitle(crop):
        # Friend names sit below a raised first line. An independent toast
        # can slide in from y=63, so ignore its clipped upper edge.
        raised = cv.inRange(crop[14:22, 42:150], (180,)*3, (255,)*3)
        line = cv.inRange(crop[49:63, 62:175], (150,)*3, (255,)*3)
        return cv.countNonZero(raised) >= 40 or (
            cv.countNonZero(line) >= 16 and np.count_nonzero(line.any(axis=1)) >= 6)

    def close(self):
        self.model.close()


class BeachLedger:
    def __init__(self, root=ROOT, clock=time.monotonic):
        self.folder = Path(root) / '赶海产物记录'
        self.clock = clock
        self.last = clock()
        self.day = server_day_key()

    def flush(self, name=None):
        now, day = self.clock(), server_day_key()
        if self.day != day:
            self._write(self.day, now - self.last, None)
            self.day, self.last = day, now
        self._write(day, now - self.last, name)
        self.last = now

    def _write(self, day, elapsed, name):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / (day + '.json')
        doc = json.loads(path.read_text(encoding='utf8')) if path.exists() else {
            'day': day, 'active_seconds': 0, 'total': 0, 'estimated_price': 0, 'items': {}}
        doc['active_seconds'] += max(0, elapsed)
        if name is not None:
            ids = BY_NAME[name]
            p = BY_ID[ids[0]]
            item = doc['items'].setdefault(name, {
                'ids': ids, 'rank': p.rank, 'price': p.price, 'count': 0})
            item['count'] += 1
            doc['total'] += 1
            doc['estimated_price'] += p.price
        doc['per_hour'] = round(doc['total'] * 3600 / max(1, doc['active_seconds']), 2)
        doc['rare'] = {k: v for k, v in doc['items'].items() if v['rank'] >= 2}
        tmp = tempfile.NamedTemporaryFile('w', dir=self.folder, encoding='utf8',
                                          newline='\n', delete=False)
        try:
            with tmp:
                json.dump(doc, tmp, ensure_ascii=False, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
