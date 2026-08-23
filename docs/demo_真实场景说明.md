# 真实场景演示 · 候选图片说明

## 首推：spar_supermarket_4000.jpg（4000×5333）
- 内容：挪威 SPAR 超市调味品货架（芥末酱 / 番茄酱 / 辣椒酱，品牌含 Idun、Heinz、Dijon 等）
- 来源：Wikimedia Commons，CC BY-SA 4.0
  文件页：https://commons.wikimedia.org/wiki/File:SPAR_kolonial_mat_varehandel_hyller_(Supermarket_interior_GROCERY_store_aisle_shelves)_Marinade_sennep_ketsjup_Dijon_Idun_Heinz_(mustard_ketchup_chili_sauce)_etc_Tj%C3%B8me_NORWAY_2023-08-31_IMG_1090.jpg
- PPT 使用：需在页脚署名（作者见文件页），标注 CC BY-SA 4.0
- 为什么合适：
  1. 商品密集、标签文字小 → 天然"看不清"，裸跑低预算必然吃亏，ECP 裁剪放大有戏
  2. 同色系瓶身多 → FSP 需要细粒度分辨（口味/品牌/颜色）
  3. 多品牌排列 → FCP 可出"X 在 Y 的左边还是右边""第几排第几个是什么"类关系题
  4. 6048×8064 原图 >> 4K，天然满足"高分辨率"设定（本文件为 4000px 宽版本）
- 建议题目（先对照图片确认后使用）：
  - FSP/OCR："从上往下数第 2 排、从左往右数第 4 瓶，标签上最大的单词是什么？"
  - FSP 属性："货架上一共有几瓶 Heinz 番茄酱？"
  - FCP 关系："Dijon 芥末酱在 Heinz 番茄酱的左边还是右边？"
  - FCP 比较："黄盖子的瓶子多还是红盖子的瓶子多？"

## 备选 1：niger_street_3200.jpg（3200×2400）
- 内容：尼日尔 Dosso 街景，人多物多（CC BY-SA）
  文件页：https://commons.wikimedia.org/wiki/File:Niger,_Dosso_(5),_busy_street.jpg
- 适合"找远处小目标 / 关系"类问题，元素较杂，出题难度高

## 备选 2-4：Pexels 三张（pexels_33324724 / 29863691 / 31024471）
- 已下载 4K 版本，Pexels 许可免费商用、无需署名（PPT 放心用）
- 原页面（被反爬挡了，浏览器打开正常）：
  https://www.pexels.com/photo/33324724/
  https://www.pexels.com/photo/29863691/
  https://www.pexels.com/photo/31024471/
- 打开「预览.html」即可查看内容并挑选

## 使用提醒
1. 进流水线前先过你们的像素闸门（min/max_pixels=1280/16384），SPAR 图 4000px 宽正好在 4K 区间内
2. 跑全 ①~④ 四个配置对比；stage-1 用修正后的 smart_resize 坐标归一化，stage-2 用压制版提示词（与 W2 一致）
3. 建议同一张图各出一道 FSP 题和一道 FCP 题，与定量结论（④ 的 FCP 全场最高等）互相印证
4. CC BY-SA 图用于 PPT 演示需署名；不想要署名的就选 Pexels 三张之一
