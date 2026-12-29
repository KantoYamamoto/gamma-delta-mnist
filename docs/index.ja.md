# MNIST Lab 日本語ガイド

[実験一覧（英語）](../README.md) · [147Bと149Bの由来](../total_size/standalone/README.ja.md) · [153Bの設計](../total_size/mnist-153/NOTES.ja.md) · [MIMO検波の応用](../total_size/mnist-153/mimo/NOTES.ja.md)

実験を始めるときは、何を固定し、何を改善したいかでフォルダを選びます。

| 研究方針 | 比べるもの | 主な実装 |
| --- | --- | --- |
| [1. 学習済みファイルを小さくする](../model_size/) | 推論器をすでに持つ相手に渡すファイルのサイズ | [γM・20バイト](../model_size/sketch/)、[ΔM・29バイト](../model_size/paired/) |
| [2. 18バイトのまま精度を上げる](../accuracy_18b/) | 学習済みファイルを18バイトに固定したときの正解率 | [NumPy版の解説](../accuracy_18b/technical.ja.md)・公式テスト95.48% |
| [3. 推論コードを含む合計サイズを小さくする](../total_size/) | 画像処理から予測までに必要なコードと重みの合計 | [147・149バイト版](../total_size/standalone/README.ja.md)、[153バイト版と短縮実験](../total_size/mnist-153/NOTES.ja.md) |

## 1. 学習結果だけを数える

[γMとΔM](../model_size/technical.ja.md)は、学習した情報を短い番号列にして、受け取り側で曲線や重みを再生成します。最小の[18バイト版](../accuracy_18b/18B.bin)も比較に含めます。18バイト版の実体は精度比較の基準として `accuracy_18b/` に一つだけ置いています。

## 2. 18バイトでの精度を比べる

18バイト版は推論コードを含めると17,535バイトです。[サイズ比較表](../README.md#learned-model-files)で、目的によって各方式の順位がどう変わるか確認できます。以下はリポジトリ直下で実行します。

```sh
python -m pip install -r accuracy_18b/requirements.txt
python -m accuracy_18b.example
python -m accuracy_18b.verify --extra
```

サンプルはオフラインで動きます。検証コマンドはMNISTと追加のQMNISTを採点し、[保存済みのハッシュ](../results.json)で予測列を照合します。

## 3. 推論プログラム全体を数える

いずれもNumPyの読み込み、画像処理、重み54文字、判定式を含みます。黒地に白い線の28×28画素の `uint8` 配列を変数 `X` に渡すと、予測した数字が `p` に入ります。NumPyの既定の整数が64ビットの環境で実行してください。

| プログラム | 合計 | 公式MNIST 1万枚 | 追加のQMNIST 5万枚 |
| --- | ---: | ---: | ---: |
| [整数のべき乗](../total_size/standalone/mnist147.py) | 147 B | 95.08% | 94.294% |
| [入力画像を加算](../total_size/standalone/mnist149.py) | 149 B | 95.21% | 94.454% |
| [Consensus](../total_size/mnist-153/consensus.py) | 153 B | 95.04% | 94.542% |
| [MIMO検波による学習](../total_size/mnist-153/mimo/candidate_covariance.py) | 153 B | 95.10% | 94.604% |

147B版と149B版は既存の公開重みから出発しました。最終探索は訓練データだけで再現できます。元の重みが作られた全過程は未確認です。2本の153B版は、既存の重みを使わず、MNIST訓練画像の先頭5万枚で学習しました。

MNISTとQMNISTで最高点のモデルが異なります。QMNISTでは、MNISTのテスト画像を復元した先頭1万枚を除外して採点しています。どちらもローカルでの測定結果です。

### 公開された重みを使わずに短くできるか

[140〜152バイトの短縮実験](../total_size/mnist-153/compact/NOTES.ja.md)では、11通りのプログラムを訓練データだけで比較しました。[140B版](../total_size/mnist-153/compact/fourier140.py)は93.18%で、145B版より37枚多く正解しました。最高は152B版の検証94.91%です。上の表の公式テストとは異なる画像で採点しています。

### 手元で確認する

リポジトリ直下からPythonとNumPyで実行します。最初のコマンドはデータをダウンロードせず、4本のファイルサイズ、文字種、import、ハッシュを調べ、縦線を描いた画像で「1」と判定するか確認します。

```sh
python -m total_size.standalone.verify --all --offline
python -m total_size.standalone.verify --all
python -m total_size.standalone.verify --all --extra
```

2つ目はMNIST、3つ目はMNISTとQMNISTを採点します。画像ごとに新しい名前空間で実行し、予測結果の列全体を[記録済みのハッシュ](../results.json)と照合します。各プログラムの再学習手順はページ上部の解説にあります。
