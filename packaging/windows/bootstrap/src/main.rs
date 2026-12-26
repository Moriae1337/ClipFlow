use sha2::{Digest, Sha256};
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, ExitCode};

fn verify(path: &Path, expected: &str, size: u64) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    // Keep the checked file locked against writes and replacement through launch.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1);
    }
    let mut file = options.open(path)?;
    let mut hash = Sha256::new();
    if file.metadata()?.len() != size
        || io::copy(&mut file, &mut hash)? != size
        || !format!("{:x}", hash.finalize()).eq_ignore_ascii_case(expected)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Installer verification failed. Download a fresh ClipFlowSetup.exe.",
        ));
    }
    Ok(file)
}

fn install() -> Result<(), Box<dyn std::error::Error>> {
    let url = option_env!("CLIPFLOW_SETUP_URL").ok_or("Missing release URL.")?;
    let hash = option_env!("CLIPFLOW_SETUP_SHA256").ok_or("Missing release checksum.")?;
    let size: u64 = option_env!("CLIPFLOW_SETUP_BYTES")
        .ok_or("Missing release size.")?
        .parse()?;
    if !url.starts_with("https://github.com/") || size == 0 || hash.len() != 64 {
        return Err("Invalid release configuration.".into());
    }
    let dir = tempfile::Builder::new().prefix("ClipFlow-").tempdir()?;
    let path = dir.path().join("setup.exe");
    let curl = std::path::PathBuf::from(env::var_os("SystemRoot").ok_or("Windows is required.")?)
        .join("System32")
        .join("curl.exe");
    println!(
        "Downloading ClipFlow for Windows ({:.1} MB)",
        size as f64 / 1e6
    );
    let status = Command::new(curl)
        .args([
            "--disable",
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "1",
            "--speed-time",
            "60",
            "--retry",
            "2",
            "--progress-bar",
            "--max-filesize",
            &size.to_string(),
            "--output",
        ])
        .arg(&path)
        .arg(url)
        .current_dir(dir.path())
        .status()?;
    if !status.success() {
        return Err("Download failed. Check your connection or use the offline installer.".into());
    }
    launch(&path, hash, size, &[])
}

fn launch(
    path: &Path,
    hash: &str,
    size: u64,
    args: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    println!("Verifying the installer...");
    let _lock = verify(path, hash, size)?;
    println!("Opening ClipFlow Setup...");
    let status = Command::new(path)
        .args(args)
        .current_dir(path.parent().unwrap())
        .status()?;
    if !status.success() {
        return Err(format!("Setup was cancelled or failed ({status}).").into());
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Err(error) = install() {
        eprintln!("ClipFlow Setup: {error}");
        print!("Press Enter to close.");
        let _ = io::stdout().flush();
        let _ = io::stdin().read_line(&mut String::new());
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_a_verified_executable_while_locked() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fixture.exe");
        let size = std::fs::copy(env::current_exe().unwrap(), &path).unwrap();
        let hash = format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap()));
        launch(&path, &hash, size, &["--list"]).unwrap();
        dir.close().unwrap();
    }

    #[test]
    fn rejects_truncation_and_same_size_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("setup.exe");
        let hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        std::fs::write(&path, b"abc").unwrap();
        assert!(verify(&path, hash, 4).is_err());
        let lock = verify(&path, hash, 3).unwrap();
        #[cfg(windows)]
        assert!(std::fs::write(&path, b"bad").is_err());
        drop(lock);
        std::fs::write(&path, b"bad").unwrap();
        assert!(verify(&path, hash, 3).is_err());
    }
}
