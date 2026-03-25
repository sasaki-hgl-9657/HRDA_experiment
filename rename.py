import os

def remove_spaces_from_filenames(root_dir):
    """
    指定されたディレクトリ内のすべての .png ファイル名から空白を削除します。

    Args:
        root_dir (str): 処理するルートディレクトリのパス
    """
    print(f"'{root_dir}' 内の .png ファイル名から空白を削除します...")
    
    # os.walkを使ってディレクトリツリーを辿る
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            # .png ファイルのみを対象とする
            if filename.endswith('.png'):
                new_filename = filename.replace(' ', '')
                
                # ファイル名が変更された場合のみ処理を行う
                if new_filename != filename:
                    old_filepath = os.path.join(dirpath, filename)
                    new_filepath = os.path.join(dirpath, new_filename)
                    
                    try:
                        os.rename(old_filepath, new_filepath)
                        print(f"  ✅ Renamed: {filename} -> {new_filename}")
                    except OSError as e:
                        print(f"  ❌ Error renaming {filename}: {e}")

# スクリプトを実行するディレクトリを指定
# ここをあなたの環境に合わせて変更してください
target_directory = '/root/data/daformer/experiment/prompt_mix1_FiltSYNTHIA/gtFine/train/train_data/'

if __name__ == "__main__":
    # 関数を実行
    if os.path.isdir(target_directory):
        remove_spaces_from_filenames(target_directory)
        print("✨ 処理が完了しました。")
    else:
        print(f"エラー: 指定されたディレクトリが見つかりません: {target_directory}")