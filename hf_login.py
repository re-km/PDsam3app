from huggingface_hub import login
print("Hugging Faceへのログインを開始します。")
print("アクセストークンを入力してください（入力中は文字が見えませんが、入力されています）。")
login()
print("ログインに成功しました！")
