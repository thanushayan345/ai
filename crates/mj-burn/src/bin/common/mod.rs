use std::collections::BTreeMap;
use std::error::Error;
use std::str::FromStr;

use mj_burn::BackendKind;

pub type CliResult<T> = Result<T, Box<dyn Error>>;

pub struct Options(BTreeMap<String, String>);

impl Options {
    pub fn parse(
        args: impl IntoIterator<Item = String>,
        values: &[&str],
        flags: &[&str],
    ) -> CliResult<Self> {
        let mut options = BTreeMap::new();
        let mut args = args.into_iter().peekable();
        while let Some(arg) = args.next() {
            let value = if flags.contains(&arg.as_str()) {
                String::new()
            } else if values.contains(&arg.as_str())
                || ["--backend", "--gpu-index"].contains(&arg.as_str())
            {
                args.next_if(|value| !value.starts_with("--"))
                    .ok_or_else(|| format!("{arg} requires a value"))?
            } else {
                return Err(format!("unknown option {arg}").into());
            };
            if options.insert(arg.clone(), value).is_some() {
                return Err(format!("option {arg} was supplied twice").into());
            }
        }
        Ok(Self(options))
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    pub fn required(&self, key: &str) -> CliResult<&str> {
        self.get(key)
            .ok_or_else(|| format!("{key} is required").into())
    }

    pub fn optional<T: FromStr>(&self, key: &str) -> CliResult<Option<T>> {
        self.get(key)
            .map(|value| {
                value
                    .parse()
                    .map_err(|_| format!("invalid value for {key}: {value}").into())
            })
            .transpose()
    }

    pub fn backend(&self) -> CliResult<BackendKind> {
        match (
            self.get("--backend").unwrap_or("cpu"),
            self.optional("--gpu-index")?,
        ) {
            ("cpu", None) => Ok(BackendKind::Cpu),
            ("cuda", index) => Ok(BackendKind::Cuda(index.unwrap_or(0))),
            ("cpu", Some(_)) => Err("--gpu-index requires --backend cuda".into()),
            (value, _) => Err(format!("unknown backend {value}; expected cpu or cuda").into()),
        }
    }
}

pub fn entry(help: &str, run: impl FnOnce(Vec<String>) -> CliResult<()>) -> std::process::ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || (args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h")) {
        println!("{help}");
        return std::process::ExitCode::SUCCESS;
    }
    match run(args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}\nUse --help for usage.");
            std::process::ExitCode::FAILURE
        }
    }
}
