from pathlib import Path
from tokenizers import BertWordPieceTokenizer

class ChineseGPT2Tokenizer:
    def __init__(self, model_path):
        model_path = Path(model_path)
        self.tokenizer = BertWordPieceTokenizer(
            str(model_path/'vocab.txt'),
            lowercase=False,
            strip_accents=None,
            clean_text=True,
            handle_chinese_chars=True,#让分词器遇到中文字符时，自动在汉字前后加空格，确保中文能被正确地按字或者按词切开，而不会把一整句话粘连成一个奇怪的单词。
        )
        # 补充《祝福》中词表无法识别的字符
        self.tokenizer.add_tokens(list("—‘’“”…帏"))

    def __len__(self):
        return self.tokenizer.get_vocab_size()

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens
        ).ids
    # encode方法不止返回了数字列表还有其他的内容，这里用.ids只取其中的数字列表

    def decode(self, token_ids, skip_special_tokens=True):
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def token_to_id(self, token):
        return self.tokenizer.token_to_id(token)


if __name__ == '__main__':
    BASE_DIR = Path(__file__).resolve().parent
    model_path = BASE_DIR / 'gpt2-chinese-cluecorpussmall'

    tokenizer = ChineseGPT2Tokenizer(model_path)

    text = '旧历的年底'

    token_ids = tokenizer.encode(text)

    print('词表大小：', len(tokenizer))
    print('原始文本：', text)
    print('编码结果：', token_ids)
    print('解码结果：', tokenizer.decode(token_ids))
