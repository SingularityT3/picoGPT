use std::{env, fs::{self, File}, io::Write, path::Path};
use indexmap::indexmap;
use minbpe::{regex::GPT4_SPLIT_PATTERN, Loadable, RegexTokenizerStruct, RegexTokenizerTrait, Saveable, Tokenizer, Trainable};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        println!("Expected `--train <input_path> <num_merges>` or `--encode <input_path> <model_path>`");
        return;
    }
    let cmd = &args[1];
    let input_path = &args[2];
    let vocab_path = &args[3];

    let mut tokenizer = RegexTokenizerStruct::new(GPT4_SPLIT_PATTERN.to_string());
    let text = fs::read_to_string(input_path).unwrap();
    println!("Loaded input text");

    if cmd == "--train" {
        let num_merges: u32 = vocab_path.parse().expect("valid positive integer");
        tokenizer.train(&text, 256 + num_merges as i32, true);
        println!("Training complete.");
    
        tokenizer.save(Path::new( "./" ), "tok");
        println!("Model saved.");
    } else if cmd == "--encode" {
        tokenizer.load(Path::new(vocab_path));
        let vocab_size = tokenizer.vocab().len();
        tokenizer.set_special_tokens(indexmap! {"<|endoftext|>".to_owned() => vocab_size as i32});
        println!("Model loaded.");

        let encoded = tokenizer.encode_special(&text, minbpe::AllowedSpecial::All);
        println!("Encoding done.");

        let mut file = File::create(Path::new("encoded.bin")).unwrap();        
        let bytes = unsafe {
            std::slice::from_raw_parts(
                encoded.as_ptr() as *const u8,
                encoded.len() *std::mem::size_of::<i32>(),
            )
        };

        file.write_all(bytes).unwrap();
    } else {
        println!("Invalid command!");
    }
}
