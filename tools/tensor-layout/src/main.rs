use std::path::PathBuf;

use anyhow::Context as _;
use clap::{Parser, ValueEnum};
use infire_model_bundle::{ModelBundle, Tensor};
use serde_json::{Map, Value, json};

/// A tool for model tensor layout inspection
#[derive(clap::Parser)]
#[command(name = "tensor-layout")]
#[command(about = "Print model's tensor layout", long_about = None)]
struct Cli {
    /// Path to the model bundle
    #[arg(value_name = "MODEL_PATH")]
    model_path: PathBuf,

    /// The output format: shapes, bytes, or mb
    #[arg(
        short,
        long,
        value_enum,
        help = "Choose the output format: 'shape', 'bytes', or 'mb'"
    )]
    output: Output,
}

/// Output format options for the model
#[derive(ValueEnum, Clone, Copy, Debug)]
enum Output {
    /// Print tensor shapes
    Shape,
    /// Print tensor sizes in bytes
    Bytes,
    /// Print tensor sizes in megabytes
    Mb,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    let bundle = ModelBundle::open(cli.model_path).context("failed to open the model bundle")?;

    let mut layout = Map::new();

    for (path, tensor) in bundle.tensors() {
        let value = output_value(cli.output, tensor);
        let path: Vec<&str> = path.split('.').collect();

        insert_output_value(&mut layout, &path, value);
    }

    let serialized_layout =
        serde_json::to_string_pretty(&layout).context("failed to serialize layout")?;

    println!("{serialized_layout}");

    Ok(())
}

fn insert_output_value(layout: &mut Map<String, Value>, path: &[&str], value: String) {
    if let Some((slug, rest)) = path.split_first() {
        let slug = slug.to_string();

        if rest.is_empty() {
            layout.insert(slug, Value::String(value));
        } else {
            let entry = layout.entry(slug).or_insert(json!({}));

            if let Value::Object(inner_map) = entry {
                insert_output_value(inner_map, rest, value);
            }
        }
    }
}

fn output_value(output: Output, tensor: &Tensor) -> String {
    match output {
        Output::Shape => format!("{:?} {:?}", tensor.dtype(), tensor.shape()),
        Output::Bytes => tensor.byte_size().to_string(),
        Output::Mb => format!("{:.2} MB", tensor.byte_size() as f64 / (1024.0 * 1024.0)),
    }
}
