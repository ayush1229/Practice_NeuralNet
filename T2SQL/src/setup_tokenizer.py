from pathlib import Path
from transformers import AutoTokenizer

SAVE_DIR = Path("T2SQL/tokenizer")


def setup_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("t5-small")

    # Add your custom structural tags as indivisible special tokens
    special_tokens = {
        "additional_special_tokens": ["<question>", "<columns>"]
    }
    num_added = tokenizer.add_special_tokens(special_tokens)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(SAVE_DIR)

    print(f"Saved tokenizer to {SAVE_DIR}/")
    print(f"Added {num_added} special tokens. Final vocab_size = {len(tokenizer)}")
    print(f"pad_token_id = {tokenizer.pad_token_id}")
    print(f"bos_token_id = {tokenizer.bos_token_id}")
    print(f"eos_token_id = {tokenizer.eos_token_id}")

    # Quick sanity check on one of your real examples
    sample_src = (
        "<question> What is terrence ross' nationality "
        "<columns> Player (text) , No. (text) , Nationality (text)"
    )
    sample_tgt = "SELECT Nationality FROM table WHERE Player = Terrence Ross"

    print("\n--- SRC Tokens ---")
    print(tokenizer.tokenize(sample_src))
    print("\n--- TGT Tokens ---")
    print(tokenizer.tokenize(sample_tgt))


if __name__ == "__main__":
    setup_tokenizer()
