mod bench;

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().collect();
    let subcmd = args.get(1).map(String::as_str).unwrap_or("bench");
    if subcmd != "bench" {
        eprintln!("Usage: specdec-cli bench [--output <md>] [--json <json>]");
        std::process::exit(1);
    }

    let mut md_path: Option<PathBuf> = None;
    let mut json_path: Option<PathBuf> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    md_path = Some(PathBuf::from(p));
                }
            }
            "--json" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    json_path = Some(PathBuf::from(p));
                }
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let report = bench::run_full_benchmark_suite();
    let md = bench::render_markdown(&report);

    if let Some(path) = md_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&path, &md).expect("failed to write markdown report");
        println!("Wrote markdown report to {}", path.display());
    } else {
        println!("{md}");
    }

    if let Some(path) = json_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let json = serde_json::to_string_pretty(&report).expect("serialize benchmark json");
        fs::write(&path, json).expect("failed to write json report");
        println!("Wrote json report to {}", path.display());
    }
}
