//! Self-updater (`tiny-voicebox update`) backed by GitHub Releases.
//!
//! Fetches the latest (or pinned `--version`) release from GitHub Releases, verifies the
//! platform archive against `SHA256SUMS.txt`, extracts the binary in pure Rust (`flate2` + `tar`
//! on Unix, `zip` on Windows), smoke-tests `--version`, atomically replaces the running executable,
//! and refreshes `~/.agents/skills/tiny-voicebox/SKILL.md` if installed.

use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{self, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use flate2::read::GzDecoder;
use hmac_sha256::Hash as Sha256;
use serde::Deserialize;
use tar::Archive;

pub const DEFAULT_RELEASE_REPO: &str = "nelsonmilian/tiny-voicebox";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone)]
pub struct UpdateOptions {
    /// GitHub `owner/repo` (default: `nelsonmilian/tiny-voicebox`).
    pub repo: String,
    /// Optional specific release tag (e.g. `v0.5.0` or `0.5.0`); `None` selects latest release.
    pub target_version: Option<String>,
    /// Check for available updates without downloading or replacing the binary.
    pub check_only: bool,
    /// Force reinstall even if already on the target version or built with CUDA.
    pub force: bool,
    /// Suppress progress output.
    pub quiet: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl SemVer {
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim().trim_start_matches(['v', 'V']);
        let s = s.split('+').next().unwrap_or(s);
        let (core, pre) = match s.split_once('-') {
            Some((c, p)) => (c, Some(p.to_string())),
            None => (s, None),
        };
        let mut parts = core.split('.');
        let major: u64 = parts
            .next()
            .context("Missing major version")?
            .parse()
            .with_context(|| format!("Invalid semver '{raw}'"))?;
        let minor: u64 = parts
            .next()
            .unwrap_or("0")
            .parse()
            .with_context(|| format!("Invalid semver '{raw}'"))?;
        let patch: u64 = parts
            .next()
            .unwrap_or("0")
            .parse()
            .with_context(|| format!("Invalid semver '{raw}'"))?;
        if parts.next().is_some() {
            bail!("Invalid semver '{raw}' (too many dot segments)");
        }
        Ok(Self {
            major,
            minor,
            patch,
            pre,
        })
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater, // release > prerelease
                (Some(_), None) => Ordering::Less,
                (Some(a), Some(b)) => a.cmp(b),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlatformAssetSpec {
    platform: &'static str,
    archive_ext: &'static str,
    bin_name: &'static str,
}

fn current_platform_spec() -> Result<PlatformAssetSpec> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    match (os, arch) {
        ("macos", "aarch64") => Ok(PlatformAssetSpec {
            platform: "macos-arm64",
            archive_ext: "tar.gz",
            bin_name: "tiny-voicebox",
        }),
        ("macos", "x86_64") => Ok(PlatformAssetSpec {
            platform: "macos-x86_64",
            archive_ext: "tar.gz",
            bin_name: "tiny-voicebox",
        }),
        ("linux", "x86_64") => Ok(PlatformAssetSpec {
            platform: "linux-x86_64",
            archive_ext: "tar.gz",
            bin_name: "tiny-voicebox",
        }),
        ("linux", "aarch64") => Ok(PlatformAssetSpec {
            platform: "linux-arm64",
            archive_ext: "tar.gz",
            bin_name: "tiny-voicebox",
        }),
        ("windows", "x86_64") => Ok(PlatformAssetSpec {
            platform: "windows-x86_64",
            archive_ext: "zip",
            bin_name: "tiny-voicebox.exe",
        }),
        _ => bail!(
            "No prebuilt release archive for platform {os}/{arch}. Build from source with `cargo build --release --manifest-path tiny-voicebox/Cargo.toml`."
        ),
    }
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

#[derive(Debug, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
}

fn build_http_agent() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .build();
    let cfg = ureq::config::Config::builder()
        .tls_config(tls)
        .timeout_global(Some(Duration::from_secs(300)))
        .build();
    ureq::Agent::new_with_config(cfg)
}

fn github_token() -> Option<String> {
    std::env::var("GITHUB_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("GH_TOKEN").ok().filter(|s| !s.trim().is_empty()))
}

fn api_get_json(agent: &ureq::Agent, url: &str) -> Result<GithubRelease> {
    let mut req = agent
        .get(url)
        .header("User-Agent", &format!("tiny-voicebox/{CURRENT_VERSION}"))
        .header("Accept", "application/vnd.github+json");
    if let Some(tok) = github_token() {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::StatusCode(404)) => {
            bail!(
                "No matching GitHub release found at {url}. If no release tag has been published yet, push a `v*` tag to trigger `.github/workflows/release.yml`."
            );
        }
        Err(e) => bail!("Failed to query GitHub Releases ({url}): {e}"),
    };
    let body = resp
        .into_body()
        .read_to_string()
        .context("Failed to read GitHub Releases API response")?;
    serde_json::from_str(&body).context("Failed to parse GitHub Releases API JSON")
}

fn download_bytes(agent: &ureq::Agent, url: &str, label: Option<&str>, quiet: bool) -> Result<Vec<u8>> {
    let mut req = agent
        .get(url)
        .header("User-Agent", &format!("tiny-voicebox/{CURRENT_VERSION}"));
    if let Some(tok) = github_token() {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    if let Some(lbl) = label {
        if !quiet {
            eprint!("  downloading {lbl} ... ");
            let _ = io::stderr().flush();
        }
    }
    let resp = req
        .call()
        .map_err(|e| anyhow!("HTTP GET {url} failed: {e}"))?;
    let mut reader = resp.into_body().into_reader();
    let mut data = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
    }
    if label.is_some() && !quiet {
        if data.len() >= 1024 * 1024 {
            eprintln!("{:.1} MB ok", data.len() as f64 / (1024.0 * 1024.0));
        } else {
            eprintln!("{:.1} KB ok", data.len() as f64 / 1024.0);
        }
    }
    Ok(data)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::hash(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Parse a `SHA256SUMS.txt` file and return the expected lowercase hex SHA-256 for `asset_name`.
pub fn parse_sha256sums(contents: &str, asset_name: &str) -> Option<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.splitn(2, |c: char| c.is_ascii_whitespace());
        let hash = parts.next()?.trim();
        let rest = parts.next()?.trim();
        let file = rest.trim_start_matches('*').trim_start_matches("./");
        let base = Path::new(file)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(file);
        if file == asset_name || base == asset_name {
            if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Some(hash.to_ascii_lowercase());
            }
        }
    }
    None
}

/// Extract the target binary bytes from a `.tar.gz` archive (matching entry by basename,
/// ignoring directories/symlinks to prevent traversal).
fn extract_binary_from_targz(archive_bytes: &[u8], bin_name: &str) -> Result<Vec<u8>> {
    let gz = GzDecoder::new(Cursor::new(archive_bytes));
    let mut archive = Archive::new(gz);
    for entry_res in archive.entries().context("Failed to read .tar.gz entries")? {
        let mut entry = entry_res?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path()?;
        let fname = path.file_name().and_then(|s| s.to_str());
        if fname == Some(bin_name) {
            let mut out = Vec::new();
            entry.read_to_end(&mut out)?;
            ensure!(!out.is_empty(), "Extracted {bin_name} from .tar.gz is empty");
            return Ok(out);
        }
    }
    bail!("Binary '{bin_name}' not found inside release .tar.gz archive");
}

/// Extract the target binary bytes from a `.zip` archive (matching entry by basename).
fn extract_binary_from_zip(archive_bytes: &[u8], bin_name: &str) -> Result<Vec<u8>> {
    let mut zip = zip::ZipArchive::new(Cursor::new(archive_bytes))
        .context("Failed to open release .zip archive")?;
    for i in 0..zip.len() {
        let mut file = zip.by_index(i)?;
        if file.is_dir() {
            continue;
        }
        let name = file.name()?.replace('\\', "/");
        let base = name.rsplit('/').next().unwrap_or(&name);
        if base == bin_name {
            let mut out = Vec::new();
            file.read_to_end(&mut out)?;
            ensure!(!out.is_empty(), "Extracted {bin_name} from .zip is empty");
            return Ok(out);
        }
    }
    bail!("Binary '{bin_name}' not found inside release .zip archive");
}

fn replace_executable(target_exe: &Path, new_binary: &[u8], verify_exec: bool) -> Result<()> {
    let parent = target_exe
        .parent()
        .with_context(|| format!("Executable {} has no parent directory", target_exe.display()))?;
    let pid = std::process::id();

    #[cfg(unix)]
    let tmp_path = parent.join(format!(".tiny-voicebox.update.{pid}.tmp"));
    #[cfg(windows)]
    let tmp_path = parent.join(format!("tiny-voicebox.update.{pid}.exe"));

    let write_res: Result<()> = (|| {
        let mut f = File::create(&tmp_path).with_context(|| {
            format!(
                "Failed to write temporary update binary at {} (check write permissions)",
                tmp_path.display()
            )
        })?;
        f.write_all(new_binary)?;
        f.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755))?;
        }
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if verify_exec {
        let check = Command::new(&tmp_path).arg("--version").output();
        match check {
            Ok(out) if out.status.success() => {}
            Ok(out) => {
                let _ = fs::remove_file(&tmp_path);
                bail!(
                    "Downloaded binary failed `--version` smoke check (exit {:?}): {}",
                    out.status.code(),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                bail!("Downloaded binary could not be executed for smoke check: {e}");
            }
        }
    }

    #[cfg(unix)]
    {
        fs::rename(&tmp_path, target_exe).with_context(|| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "Failed to replace {} with downloaded update",
                target_exe.display()
            )
        })?;
    }

    #[cfg(windows)]
    {
        let backup = target_exe.with_extension("exe.old");
        let _ = fs::remove_file(&backup);
        fs::rename(target_exe, &backup).with_context(|| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "Failed to move running {} aside to {}",
                target_exe.display(),
                backup.display()
            )
        })?;
        if let Err(e) = fs::rename(&tmp_path, target_exe) {
            let _ = fs::rename(&backup, target_exe);
            let _ = fs::remove_file(&tmp_path);
            bail!("Failed to move new binary into {}: {e}", target_exe.display());
        }
    }

    Ok(())
}

fn maybe_refresh_global_skill(new_exe: &Path, quiet: bool) {
    let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) else {
        return;
    };
    let skill_path = PathBuf::from(home)
        .join(".agents")
        .join("skills")
        .join("tiny-voicebox")
        .join("SKILL.md");
    if !skill_path.is_file() {
        return;
    }
    match Command::new(new_exe)
        .args(["skill", "--install", "--global"])
        .output()
    {
        Ok(out) if out.status.success() => {
            if !quiet {
                eprintln!("  refreshed {}", skill_path.display());
            }
        }
        _ => {}
    }
}

pub fn run_update(opts: &UpdateOptions) -> Result<()> {
    run_update_for_exe(opts, None)
}

/// Core update entry point; `override_exe` is used by tests to avoid mutating the test binary.
pub fn run_update_for_exe(opts: &UpdateOptions, override_exe: Option<&Path>) -> Result<()> {
    #[cfg(any(feature = "cuda", feature = "ort-cuda"))]
    if !opts.check_only && !opts.force {
        bail!(
            "This binary was compiled with NVIDIA CUDA support, while official GitHub releases are CPU/Metal builds. Pass `--force` to overwrite it anyway, or pull and rebuild with `cargo build --release --features cuda --manifest-path tiny-voicebox/Cargo.toml`."
        );
    }

    let spec = current_platform_spec()?;
    let api_base = std::env::var("TINY_VOICEBOX_UPDATE_API_BASE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://api.github.com".to_string());
    let api_base = api_base.trim_end_matches('/');

    let url = match &opts.target_version {
        Some(ver) => {
            let tag = if ver.starts_with('v') || ver.starts_with('V') {
                ver.clone()
            } else {
                format!("v{ver}")
            };
            format!("{api_base}/repos/{}/releases/tags/{tag}", opts.repo)
        }
        None => format!("{api_base}/repos/{}/releases/latest", opts.repo),
    };

    let agent = build_http_agent();
    let release = api_get_json(&agent, &url)?;

    let current_sv = SemVer::parse(CURRENT_VERSION)?;
    let remote_sv = SemVer::parse(&release.tag_name)?;
    let explicit_pin = opts.target_version.is_some();

    if opts.check_only {
        match remote_sv.cmp(&current_sv) {
            Ordering::Greater => {
                println!(
                    "Update available: v{CURRENT_VERSION} -> {} ({})",
                    release.tag_name,
                    if release.html_url.is_empty() {
                        format!("https://github.com/{}/releases/tag/{}", opts.repo, release.tag_name)
                    } else {
                        release.html_url.clone()
                    }
                );
                println!("Run `tiny-voicebox update` to install.");
            }
            Ordering::Equal => {
                println!("tiny-voicebox is up to date (v{CURRENT_VERSION}).");
            }
            Ordering::Less => {
                println!(
                    "Running v{CURRENT_VERSION} (newer than release {}).",
                    release.tag_name
                );
            }
        }
        return Ok(());
    }

    if !opts.force && !explicit_pin {
        match remote_sv.cmp(&current_sv) {
            Ordering::Equal => {
                println!("tiny-voicebox is already up to date (v{CURRENT_VERSION}).");
                return Ok(());
            }
            Ordering::Less => {
                println!(
                    "tiny-voicebox v{CURRENT_VERSION} is newer than latest release {} (pass --force to downgrade).",
                    release.tag_name
                );
                return Ok(());
            }
            Ordering::Greater => {}
        }
    }

    let asset_name = format!(
        "tiny-voicebox-{}-{}.{}",
        release.tag_name, spec.platform, spec.archive_ext
    );
    let archive_asset = release
        .assets
        .iter()
        .find(|a| a.name == asset_name)
        .with_context(|| {
            format!(
                "Release {} does not contain expected asset '{asset_name}'",
                release.tag_name
            )
        })?;
    let sums_asset = release
        .assets
        .iter()
        .find(|a| a.name == "SHA256SUMS.txt")
        .with_context(|| {
            format!(
                "Release {} is missing SHA256SUMS.txt; refusing unverified binary update",
                release.tag_name
            )
        })?;

    if !opts.quiet {
        eprintln!(
            "Updating tiny-voicebox: v{CURRENT_VERSION} -> {} ({})",
            release.tag_name, spec.platform
        );
    }

    let sums_bytes = download_bytes(&agent, &sums_asset.browser_download_url, None, opts.quiet)?;
    let sums_text = String::from_utf8(sums_bytes).context("SHA256SUMS.txt is not valid UTF-8")?;
    let expected_sha = parse_sha256sums(&sums_text, &asset_name).with_context(|| {
        format!("SHA256SUMS.txt does not list a SHA-256 entry for '{asset_name}'")
    })?;

    let archive_bytes = download_bytes(
        &agent,
        &archive_asset.browser_download_url,
        Some(&asset_name),
        opts.quiet,
    )?;
    let got_sha = sha256_hex(&archive_bytes);
    if got_sha != expected_sha {
        bail!(
            "SHA-256 verification failed for {asset_name}: expected {expected_sha}, got {got_sha}"
        );
    }
    if !opts.quiet {
        eprintln!("  sha256 verified ({})", &got_sha[..12]);
    }

    let new_bin = match spec.archive_ext {
        "tar.gz" => extract_binary_from_targz(&archive_bytes, spec.bin_name)?,
        "zip" => extract_binary_from_zip(&archive_bytes, spec.bin_name)?,
        ext => bail!("Unsupported archive extension '{ext}'"),
    };

    let target_exe: PathBuf = match override_exe {
        Some(p) => p.to_path_buf(),
        None => {
            let cur = std::env::current_exe().context("Could not locate running executable")?;
            fs::canonicalize(&cur).unwrap_or(cur)
        }
    };

    let verify_exec = override_exe.is_none();
    replace_executable(&target_exe, &new_bin, verify_exec)?;

    if override_exe.is_none() {
        maybe_refresh_global_skill(&target_exe, opts.quiet);
    }

    println!(
        "Updated tiny-voicebox to {} ({})",
        release.tag_name,
        target_exe.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::BufRead;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn semver_ordering_handles_v_prefix_and_prerelease() -> Result<()> {
        let a = SemVer::parse("0.4.0")?;
        let b = SemVer::parse("v0.5.0-rc.1")?;
        let c = SemVer::parse("v0.5.0")?;
        let d = SemVer::parse("v1.0.0")?;
        assert!(a < b);
        assert!(b < c);
        assert!(c < d);
        assert_eq!(SemVer::parse("v0.4.0")?, a);
        Ok(())
    }

    #[test]
    fn sha256sums_parser_handles_standard_and_binary_formats() {
        let h1 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let h2 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let txt = format!(
            "{h1}  tiny-voicebox-v0.5.0-macos-arm64.tar.gz\n{h2} *./tiny-voicebox-v0.5.0-windows-x86_64.zip\n"
        );
        assert_eq!(
            parse_sha256sums(&txt, "tiny-voicebox-v0.5.0-macos-arm64.tar.gz").as_deref(),
            Some(h1)
        );
        assert_eq!(
            parse_sha256sums(&txt, "tiny-voicebox-v0.5.0-windows-x86_64.zip").as_deref(),
            Some(h2)
        );
        assert_eq!(parse_sha256sums(&txt, "missing.tar.gz"), None);
    }

    #[test]
    fn targz_and_zip_extractors_recover_binary_bytes() -> Result<()> {
        let payload = b"#!/bin/sh\necho tiny-voicebox 9.9.9\n";

        // Build .tar.gz in memory
        let mut gz_buf = Vec::new();
        {
            let enc = GzEncoder::new(&mut gz_buf, Compression::default());
            let mut builder = tar::Builder::new(enc);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(payload.len() as u64);
            hdr.set_mode(0o755);
            hdr.set_cksum();
            builder.append_data(&mut hdr, "tiny-voicebox-v9.9.9/tiny-voicebox", &payload[..])?;
            builder.into_inner()?.finish()?;
        }
        assert_eq!(extract_binary_from_targz(&gz_buf, "tiny-voicebox")?, payload);

        // Build .zip in memory
        let mut zip_buf = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut zip_buf);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            zw.start_file("tiny-voicebox-v9.9.9/tiny-voicebox.exe", opts)?;
            zw.write_all(payload)?;
            zw.finish()?;
        }
        assert_eq!(
            extract_binary_from_zip(zip_buf.get_ref(), "tiny-voicebox.exe")?,
            payload
        );
        Ok(())
    }

    #[test]
    fn end_to_end_update_against_local_mock_release_server() -> Result<()> {
        let spec = current_platform_spec()?;
        let new_payload = b"mock-updated-tiny-voicebox-binary-v9.9.9";
        let tag = "v9.9.9";
        let asset_name = format!("tiny-voicebox-{tag}-{}.{}", spec.platform, spec.archive_ext);

        let archive_bytes = if spec.archive_ext == "tar.gz" {
            let mut buf = Vec::new();
            let enc = GzEncoder::new(&mut buf, Compression::default());
            let mut builder = tar::Builder::new(enc);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(new_payload.len() as u64);
            hdr.set_mode(0o755);
            hdr.set_cksum();
            builder.append_data(
                &mut hdr,
                format!("tiny-voicebox-{tag}-{}/{}", spec.platform, spec.bin_name),
                &new_payload[..],
            )?;
            builder.into_inner()?.finish()?;
            buf
        } else {
            let mut cursor = Cursor::new(Vec::new());
            {
                let mut zw = zip::ZipWriter::new(&mut cursor);
                let opts = zip::write::SimpleFileOptions::default();
                zw.start_file(
                    format!("tiny-voicebox-{tag}-{}/{}", spec.platform, spec.bin_name),
                    opts,
                )?;
                zw.write_all(new_payload)?;
                zw.finish()?;
            }
            cursor.into_inner()
        };

        let archive_sha = sha256_hex(&archive_bytes);
        let sums_body = format!("{archive_sha}  {asset_name}\n").into_bytes();

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let base_url = format!("http://{addr}");

        let release_json = serde_json::json!({
            "tag_name": tag,
            "html_url": format!("{base_url}/releases/{tag}"),
            "assets": [
                {
                    "name": asset_name,
                    "browser_download_url": format!("{base_url}/dl/archive")
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": format!("{base_url}/dl/sums")
                }
            ]
        })
        .to_string()
        .into_bytes();

        let server = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut req_line = String::new();
                let mut reader = io::BufReader::new(stream.try_clone().unwrap());
                let _ = reader.read_line(&mut req_line);
                // Drain headers
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                        break;
                    }
                }
                let (ct, body): (&str, &[u8]) = if req_line.contains("/releases/latest") {
                    ("application/json", &release_json)
                } else if req_line.contains("/dl/sums") {
                    ("text/plain", &sums_body)
                } else {
                    ("application/octet-stream", &archive_bytes)
                };
                let resp_hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp_hdr.as_bytes());
                let _ = stream.write_all(body);
                let _ = stream.flush();
            }
        });

        let tmp_dir = std::env::temp_dir().join(format!("tiny-voicebox-upd-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir)?;
        let fake_exe = tmp_dir.join(spec.bin_name);
        fs::write(&fake_exe, b"old-binary")?;

        std::env::set_var("TINY_VOICEBOX_UPDATE_API_BASE", &base_url);
        let res = run_update_for_exe(
            &UpdateOptions {
                repo: DEFAULT_RELEASE_REPO.to_string(),
                target_version: None,
                check_only: false,
                force: false,
                quiet: true,
            },
            Some(&fake_exe),
        );
        std::env::remove_var("TINY_VOICEBOX_UPDATE_API_BASE");
        let _ = server.join();
        res?;

        let updated = fs::read(&fake_exe)?;
        assert_eq!(updated, new_payload);
        let _ = fs::remove_dir_all(&tmp_dir);
        Ok(())
    }
}
