# MNIST Lab 日本語ガイド

[実験一覧（英語）](../README.md) · [147Bと149Bの由来](../standalone/README.ja.md) · [153Bの設計](../mnist-153/NOTES.ja.md) · [MIMO検波の応用](../mnist-153/mimo/NOTES.ja.md)

## 画像を渡すだけで実行できるプログラム

いずれもNumPyの読み込み、画像処理、重み54文字、判定式を含みます。黒地に白い線の28×28画素の `uint8` 配列を変数 `X` に渡すと、予測した数字が `p` に入ります。NumPyの既定の整数が64ビットの環境で実行してください。

| プログラム | 合計 | 公式MNIST 1万枚 | 追加のQMNIST 5万枚 |
| --- | ---: | ---: | ---: |
| [整数のべき乗](../standalone/mnist147.py) | 147 B | 95.08% | 94.294% |
| [入力画像を加算](../standalone/mnist149.py) | 149 B | 95.21% | 94.454% |
| [Consensus](../mnist-153/consensus.py) | 153 B | 95.04% | 94.542% |
| [MIMO検波による学習](../mnist-153/mimo/candidate_covariance.py) | 153 B | 95.10% | 94.604% |

147B版と149B版は既存の公開重みから出発しました。最終探索は訓練データだけで再現できます。元の重みが作られた全過程は未確認です。2本の153B版は、既存の重みを使わず、MNIST訓練画像の先頭5万枚で学習しました。

MNISTとQMNISTで最高点のモデルが異なります。QMNISTでは、MNISTのテスト画像を復元した先頭1万枚を除外して採点しています。どちらもローカルでの測定結果です。

## 手元で確認する

リポジトリ直下からPythonとNumPyで実行します。最初のコマンドはデータをダウンロードせず、4本のファイルサイズ、文字種、import、ハッシュを調べ、縦線を描いた画像で「1」と判定するか確認します。

```sh
python -m standalone.verify --all --offline
python -m standalone.verify --all
python -m standalone.verify --all --extra
```

2つ目はMNIST、3つ目はMNISTとQMNISTを採点します。画像ごとに新しい名前空間で実行し、予測結果の列全体を[記録済みのハッシュ](../results.json)と照合します。各プログラムの再学習手順はページ上部の解説にあります。

## 学習したデータの大きさを比べる実験

[18Bの曲線モデル](numpy18.ja.md)と[20BのγM、29BのΔM](technical.ja.md)のバイト数は、学習したデータだけを数えています。例えば18B版を動かすには、別途17,517BのPythonコードが必要です。推論コードを含めた合計は[サイズ比較表](../README.md#learned-model-files)で確認できます。
