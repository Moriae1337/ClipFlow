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

enum Request {
    Direct,
    Metadata,
    Asset,
}

fn download(
    url: &str,
    mut fetch: impl FnMut(&str, Request) -> io::Result<Vec<u8>>,
) -> io::Result<()> {
    match fetch(url, Request::Direct) {
        Ok(_) => return Ok(()),
        Err(error) => eprintln!("Direct download failed ({error}). Trying the GitHub API..."),
    }
    let invalid = || io::Error::other("Missing GitHub release asset");
    let (repo, path) = url
        .strip_prefix("https://github.com/")
        .and_then(|s| s.split_once("/releases/download/"))
        .ok_or_else(invalid)?;
    let (tag, name) = path.split_once('/').ok_or_else(invalid)?;
    let api = format!("https://api.github.com/repos/{repo}/releases");
    let data = fetch(&format!("{api}/tags/{tag}"), Request::Metadata)?;
    let release: serde_json::Value = serde_json::from_slice(&data)?;
    // Never take a download URL or a checksum from the response.
    let id = release["assets"]
        .as_array()
        .and_then(|assets| assets.iter().find(|asset| asset["name"] == name))
        .and_then(|asset| asset["id"].as_u64())
        .ok_or_else(invalid)?;
    fetch(&format!("{api}/assets/{id}"), Request::Asset)?;
    Ok(())
}

fn request(url: &str, kind: Request, path: &Path, size: u64) -> io::Result<Vec<u8>> {
    #[cfg(windows)]
    let curl = std::path::PathBuf::from(
        env::var_os("SystemRoot").ok_or_else(|| io::Error::other("Missing SystemRoot"))?,
    )
    .join("System32")
    .join("curl.exe");
    #[cfg(unix)]
    let curl = "/usr/bin/curl";
    let mut command = Command::new(curl);
    command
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
        ])
        .current_dir(path.parent().unwrap());
    if matches!(kind, Request::Metadata) {
        let response = command
            .args([
                "4194304",
                "--max-time",
                "45",
                "--silent",
                "--show-error",
                url,
            ])
            .output()?;
        if response.status.success() {
            return Ok(response.stdout);
        }
        return Err(io::Error::other("GitHub release lookup failed"));
    }
    command.arg(size.to_string());
    if matches!(kind, Request::Asset) {
        command.args(["--header", "Accept: application/octet-stream", "--http1.1"]);
    }
    let status = command.arg("--output").arg(path).arg(url).status()?;
    if !status.success() {
        return Err(io::Error::other(format!("curl {status}")));
    }
    Ok(Vec::new())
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
    println!(
        "Downloading ClipFlow for {} ({:.1} MB)",
        env::consts::OS,
        size as f64 / 1e6
    );
    download(url, |address, kind| request(address, kind, &path, size)).map_err(|error| {
        format!("Download failed ({error}). Download the full installer from {url}")
    })?;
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
    #[ignore = "Downloads the published Windows installer from GitHub"]
    fn verifies_public_installer_after_503() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("setup.exe");
        let size = 198394965;
        let url = "https://github.com/Moriae1337/ClipFlow/releases/download/v0.0.2/ClipFlow-0.0.2-windows-x64-setup.exe";
        download(url, |address, kind| match kind {
            Request::Direct => Err(io::Error::other("HTTP 503")),
            _ => request(address, kind, &path, size),
        })
        .unwrap();
        verify(
            &path,
            "5a47afc8bf860686502fcb13d29c5bcab595845d25a111389327dd7830b37532",
            size,
        )
        .unwrap();
    }

    #[test]
    fn retries_failed_release_download_through_matching_api_asset() {
        let url = "https://github.com/org/repo/releases/download/v1/setup.exe";
        let mut requests = Vec::new();
        download(url, |address, kind| {
            requests.push(address.to_owned());
            match kind {
                Request::Direct => Err(io::Error::other("HTTP 503")),
                Request::Metadata => Ok(
                    br#"{"assets":[{"name":"other","id":3},{"name":"setup.exe","id":42}]}"#
                        .to_vec(),
                ),
                Request::Asset => Ok(vec![]),
            }
        })
        .unwrap();
        assert_eq!(
            requests,
            [
                url,
                "https://api.github.com/repos/org/repo/releases/tags/v1",
                "https://api.github.com/repos/org/repo/releases/assets/42",
            ]
        );
        assert!(download(url, |_, _| Err(io::Error::other("HTTP 503"))).is_err());
    }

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
