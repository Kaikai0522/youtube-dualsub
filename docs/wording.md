# 介面用語

通用規則見 ~/.claude/skills/ui-copy-write/rules.md，這裡只寫這個專案的。

## 專案規則

- 狀態文字後面會自動接百分比，所以階段名稱只寫名詞或短動詞，例：「語音辨識」「翻譯草稿」
- 草稿顯示期間的狀態固定寫成「字幕：草稿（目前階段）」，括號內不再放括號

## 用語表

| 不要用 | 改用 |
|---|---|
| 人工字幕、手動字幕 | 官方字幕 |
| 自動產生的字幕、機器字幕 | YouTube 自動字幕 |
| 初稿、暫時字幕、預覽字幕 | 草稿 |

## 文字在哪些檔案

- `extension/content.js`：播放器按鈕與左上角狀態文字（`STAGE_LABELS`、`MESSAGE_LABELS`、`setStatus`）
- `extension/popup.html`：設定視窗的標題、選項與說明
- `extension/popup.js`：設定視窗的連線狀態與儲存結果
- `extension/manifest.json`：擴充功能的名稱與說明

## 改進程式時

- 後端的進度訊息是英文（同時用在紀錄與 CLI）。新增一種進度時，要在 `content.js` 的 `STAGE_LABELS` 或 `MESSAGE_LABELS` 補上中文，否則只會顯示階段名稱
