# FC東京 ホームゲーム入場者数予測 API

FC東京のホームゲームを対象に、試合条件と直近の入場者数から観客動員を予測する **FastAPI ベースの予測API** です。

過去のJ1リーグのFC東京ホームゲームデータを用いて構築した **OLS（最小二乗法）モデル** を、API経由で呼び出せる形にしています。

## Overview

このプロジェクトでは、分析用に作成した観客動員予測モデルを整理し、学習済みモデルを `model.pkl` として保存したうえで、FastAPIから推論できるようにしています。

```text
JSON request
    ↓
FastAPI
    ↓
predict_match()
    ↓
OLS model (model.pkl)
    ↓
JSON response
```

API起動時には再学習せず、リポジトリに含まれる学習済みモデル `model.pkl` を読み込みます。

## Features

予測には主に以下の特徴量を使用します。

- 対戦相手
- 土日祝フラグ
- 国立競技場フラグ
- コロナ禍ダミー（2020・2021年）
- 直前3ホームゲームの平均入場者数

直近入場者数の特徴量は、

```python
shift(1).rolling(3).mean()
```

として作成しており、予測対象試合自身や未来の試合の入場者数が混入しないようにしています。

天候、スコア、キックオフ時刻は使用していません。

## Project Structure

```text
fastapi-FCTOKYO/
├── main.py                # FastAPIアプリケーション
├── fctokyo_modeling.py    # 前処理・学習・予測ロジック
├── model.pkl              # 学習済みOLSモデル
├── predict.ipynb          # 予測確認用Notebook
├── requirements.txt       # Python依存パッケージ
├── tests/                 # テストコード
└── .gitignore
```

## Setup

リポジトリをクローンします。

```bash
git clone https://github.com/tasskkiu2/fastapi-FCTOKYO.git
cd fastapi-FCTOKYO
```

仮想環境を作成して有効化します。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

必要なパッケージをインストールします。

```bash
pip install -r requirements.txt
```

## Run API

FastAPIの開発サーバーを起動します。

```bash
fastapi dev main.py
```

または、

```bash
uvicorn main:app --reload
```

起動後、Swagger UIを利用できます。

```text
http://127.0.0.1:8000/docs
```

Swagger UIから `POST /predict` を直接試すことができます。

## API

### POST /predict

FC東京ホームゲーム1試合の予測入場者数を返します。

#### Request

```json
{
  "opponent": "浦和",
  "is_holiday": true,
  "is_national": false,
  "previous_attendances": [25000, 28000, 30000],
  "season": 2024
}
```

| Field | Type | Description |
| --- | --- | --- |
| `opponent` | string | 対戦相手 |
| `is_holiday` | boolean | 土日祝の場合 `true` |
| `is_national` | boolean | 国立競技場開催の場合 `true` |
| `previous_attendances` | array | 直前3ホームゲームの入場者数 |
| `season` | integer | 対象シーズン |

`previous_attendances` は、古い試合から新しい試合の順に3件指定します。

#### Response

```json
{
  "predicted_attendance": 28642
}
```

## curl Example

Swagger UIを使わず、ターミナルからリクエストを送ることもできます。

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "opponent": "浦和",
    "is_holiday": true,
    "is_national": false,
    "previous_attendances": [25000, 28000, 30000],
    "season": 2024
  }'
```

## Model

予測モデルには `statsmodels` のOLSを使用しています。

モデル構築時は2015〜2023年を学習データ、2024年をホールドアウトデータとして評価する構成です。

`fctokyo_modeling.py` には以下の処理を分離しています。

- データ読み込み
- 基本特徴量の生成
- 時系列特徴量の生成
- 特徴量行列の作成
- 学習 / テスト分割
- OLS学習
- 評価
- 1試合単位の予測

APIではこれらを毎回実行するのではなく、保存済みの `model.pkl` を読み込んで推論のみ行います。

## Retraining

モデルを再学習する場合は、以下のCSVをローカルに配置する必要があります。

```text
data/raw/J1_tokyo_home_2015-2024.csv
```

CSVファイルは `.gitignore` の `*.csv` によりGit管理対象外です。

データを配置した状態で、

```bash
python fctokyo_modeling.py
```

を実行すると、2024年ホールドアウトに対する R² と RMSE を確認できます。

## Test

```bash
python -B -m unittest discover -s tests -v
```

テストでは主に、

- 時系列特徴量への未来情報の混入防止
- 学習期間とテスト期間の分割
- 予測値の整合性
- 不正な入力の拒否
- 天候特徴量を使用していないこと

を確認します。

## Notes

- 予測値はOLSモデルの生の出力です。
- スタジアム収容人数による上限制約は行っていません。
- 学習時に存在しない対戦相手は `predict_match()` で拒否します。
- APIは学習済みモデルの推論用途を想定しています。

## Tech Stack

- Python
- FastAPI
- Pydantic
- pandas
- NumPy
- statsmodels
- scikit-learn
- joblib
