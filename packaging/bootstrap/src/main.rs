use sha2::{Digest, Sha256};
use std::env;
use std::fs::{File, OpenOptions};
use std::io;
#[cfg(windows)]
use std::io::Write;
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
            "Installer verification failed. Download a fresh copy of ClipFlow Setup.",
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
    #[cfg(target_os = "linux")]
    let dest = env::current_dir()?.join("ClipFlow");
    #[cfg(target_os = "linux")]
    if dest.try_exists()? {
        return Err("./ClipFlow already exists. Run setup in another directory.".into());
    }
    let dir = tempfile::Builder::new().prefix("ClipFlow-").tempdir()?;
    #[cfg(windows)]
    let path = dir.path().join("setup.exe");
    #[cfg(target_os = "macos")]
    let path = dir.path().join("ClipFlow.dmg");
    #[cfg(target_os = "linux")]
    let path = dir.path().join("ClipFlow.tar.xz");
    #[cfg(windows)]
    let curl = std::path::PathBuf::from(env::var_os("SystemRoot").ok_or("Windows is required.")?)
        .join("System32")
        .join("curl.exe");
    #[cfg(unix)]
    let curl = "/usr/bin/curl";
    println!(
        "Downloading ClipFlow for {} ({:.1} MB)",
        env::consts::OS,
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
    println!("Verifying the installer...");
    let _lock = verify(&path, hash, size)?;
    println!("Opening ClipFlow Setup...");
    #[cfg(windows)]
    let status = Command::new(&path).current_dir(dir.path()).status()?;
    #[cfg(target_os = "macos")]
    let status = Command::new("/usr/bin/hdiutil")
        .args(["attach", "-readonly", "-autoopen"])
        .arg(&path)
        .status()?;
    #[cfg(target_os = "linux")]
    let status = unpack(&path, &dest)?;
    if !status.success() {
        return Err(format!("Setup was cancelled or failed ({status}).").into());
    }
    #[cfg(target_os = "linux")]
    println!("Installed in ./ClipFlow. Run ./ClipFlow/ClipFlow to start Live.");
    Ok(())
}

#[cfg(any(test, target_os = "linux"))]
const TAR: &str = if cfg!(windows) {
    "tar.exe"
} else {
    "/usr/bin/tar"
};

#[cfg(any(test, target_os = "linux"))]
fn unpack(path: &Path, dest: &Path) -> io::Result<std::process::ExitStatus> {
    // Never merge a portable installation into an existing directory.
    std::fs::create_dir(dest)?;
    Command::new(TAR)
        .args(["--strip-components=1", "--no-same-owner", "-xJf"])
        .arg(path)
        .current_dir(dest)
        .status()
}

fn main() -> ExitCode {
    if let Err(error) = install() {
        eprintln!("ClipFlow Setup: {error}");
        #[cfg(windows)]
        {
            print!("Press Enter to close.");
            let _ = io::stdout().flush();
            let _ = io::stdin().read_line(&mut String::new());
        }
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_portable_package_without_overwriting_an_installation() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("test.tar.xz");
        let dest = dir.path().join("ClipFlow");
        std::fs::create_dir(dir.path().join("bundle")).unwrap();
        std::fs::write(dir.path().join("bundle/ClipFlow"), b"fixture").unwrap();
        assert!(Command::new(TAR)
            .args(["-cJf", "test.tar.xz", "bundle"])
            .current_dir(dir.path())
            .status()
            .unwrap()
            .success());
        assert!(unpack(&archive, &dest).unwrap().success());
        assert_eq!(std::fs::read(dest.join("ClipFlow")).unwrap(), b"fixture");
        assert_eq!(
            unpack(&archive, &dest).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
    }

    #[test]
    fn starts_a_verified_executable_while_locked() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fixture.exe");
        let size = std::fs::copy(env::current_exe().unwrap(), &path).unwrap();
        let hash = format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap()));
        let lock = verify(&path, &hash, size).unwrap();
        assert!(Command::new(&path)
            .arg("--list")
            .status()
            .unwrap()
            .success());
        drop(lock);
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
