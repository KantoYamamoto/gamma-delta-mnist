# MNIST Lab 日本語ガイド

[実験一覧（英語）](../README.md) · [147Bと149Bの由来](../total_size/standalone/README.ja.md) · [153Bの設計](../total_size/mnist-153/NOTES.ja.md) · [MIMO検波の応用](../total_size/mnist-153/mimo/NOTES.ja.md)

実験を始めるときは、何を固定し、何を改善したいかでフォルダを選びます。

| 研究方針 | 比べるもの | 主な実装 |
| --- | --- | --- |
| [1. 学習済みファイルを小さくする](../model_size/) | 推論器をすでに持つ相手に渡すファイルのサイズ | [γM・20バイト](../model_size/sketch/)、[ΔM・29バイト](../model_size/paired/) |
| [2. 18バイトのまま精度を上げる](../accuracy_18b/) | 学習済みファイルを18バイトに固定したときの正解率 | [手本の変形](../accuracy_18b/technical.ja.md)・公式テスト95.72% |
| [3. 推論コードを含む合計サイズを小さくする](../total_size/) | 画像処理から予測までに必要なコードと重みの合計 | [147・149バイト版](../total_size/standalone/README.ja.md)、[153バイト版と短縮実験](../total_size/mnist-153/NOTES.ja.md) |

## 1. 学習結果だけを数える

[γMとΔM](../model_size/technical.ja.md)は、学習した情報を短い番号列にして、受け取り側で曲線や重みを再生成します。最小の[18バイト版](../accuracy_18b/18B.bin)も比較に含めます。18バイト版の実体は精度比較の基準として `accuracy_18b/` に一つだけ置いています。

## 2. 18バイトでの精度を比べる

同じ18バイトを使い、元の手本と、傾きや線幅を変えた12組の手本を比べます。正解率は公式テストで95.48%から**95.72%**、追加のQMNISTで94.968%から**95.348%**になりました。[追加コード](../accuracy_18b/transformed.py)は2,632バイトで、推論に必要な合計サイズは17,535バイトから20,167バイトに増えます。[サイズ比較表](../README.md#learned-model-files)で、目的によって各方式の順位がどう変わるか確認できます。以下はリポジトリ直下で実行します。

```sh
python -m pip install -r accuracy_18b/requirements.txt
python -m accuracy_18b.example
python -m accuracy_18b.verify --extra
python -m accuracy_18b.verify --transformed --extra
```

サンプルはオフラインで動きます。検証コマンドはMNISTと追加のQMNISTを採点し、[保存済みのハッシュ](../results.json)で予測列を照合します。

## 3. 推論プログラム全体を数える

いずれもNumPyの読み込み、画像処理、重み48文字または54文字、判定式を含みます。黒地に白い線の28×28画素の `uint8` 配列を変数 `X` に渡すと、予測した数字が `p` に入ります。NumPyの既定の整数が64ビットの環境で実行してください。

| プログラム | 合計 | 公式MNIST 1万枚 | 追加のQMNIST 5万枚 |
| --- | ---: | ---: | ---: |
| [フーリエ変換とタブー探索](../total_size/mnist-153/compact/tabu140.py) | 140 B | 92.57% | 91.932% |
| [整数のべき乗](../total_size/standalone/mnist147.py) | 147 B | 95.08% | 94.294% |
| [入力画像を加算](../total_size/standalone/mnist149.py) | 149 B | 95.21% | 94.454% |
| [Consensus](../total_size/mnist-153/consensus.py) | 153 B | 95.04% | 94.542% |
| [MIMO検波による学習](../total_size/mnist-153/mimo/candidate_covariance.py) | 153 B | 95.10% | 94.604% |
| [重みの一部を再学習](../total_size/mnist-153/mimo/trial_refocus.py) | 153 B | **95.35%** | **94.656%** |

147B版と149B版は既存の公開重みから出発しました。最終探索は訓練データだけで再現できます。元の重みが作られた全過程は未確認です。140B版と3本の153B版で使う重みは、いずれもMNIST訓練画像の先頭5万枚から得たものです。

新しい153B版はMIMO版に比べてMNISTで25枚、追加のQMNISTで26枚多く正解しました。公式MNISTで96%まであと65枚です。QMNISTでは、MNISTのテスト画像を復元した先頭1万枚を除外して採点しています。どちらもローカルでの測定結果です。

### 公開された重みを使わずに短くできるか

[140〜152バイトの短縮実験](../total_size/mnist-153/compact/NOTES.ja.md)では、12本を訓練用の末尾1万枚で比較しました。同じ140Bで重みの選び方を変えると、9,318枚から9,329枚に増えました。後者を固定して公式テストで採点すると9,257枚で、95%まであと243枚です。

[学習可能なベクトル量子化（TVQ）](../total_size/mnist-153/tvq/NOTES.ja.md)は、学習中だけ実数の重みを持ちます。同じ追加探索を行った3回の検証平均では、153Bで94.48%から94.60%、140Bで92.41%から92.35%になりました。既存版はどちらも更新していません。

### 手元で確認する

リポジトリ直下からPythonとNumPyで実行します。最初のコマンドはデータをダウンロードせず、6本のファイルサイズ、文字種、import、ハッシュを調べ、縦線を描いた画像で「1」と判定するか確認します。

```sh
python -m total_size.standalone.verify --all --offline
python -m total_size.standalone.verify --all
python -m total_size.standalone.verify --all --extra
```

2つ目はMNIST、3つ目はMNISTとQMNISTを採点します。画像ごとに新しい名前空間で実行し、予測結果の列全体を[記録済みのハッシュ](../results.json)と照合します。各プログラムの再学習手順はページ上部の解説にあります。
