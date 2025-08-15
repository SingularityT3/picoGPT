use std::{fs, path::Path};
use minbpe::{regex::GPT4_SPLIT_PATTERN, RegexTokenizerStruct, Saveable, Trainable};

fn main() {
    let text = fs::read_to_string("input.txt").expect("file `input.txt`");
    
    let mut tokenizer = RegexTokenizerStruct::new(GPT4_SPLIT_PATTERN.to_string());
    tokenizer.train(&text, 256 + 2000, true);
    println!("Training complete.");

    tokenizer.save(Path::new( "./" ), "tok2k");
    println!("Model saved.");
}
