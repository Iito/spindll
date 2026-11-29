// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Lockfile {
    pub pid: u32,
    /// Address the server bound. Lockfiles written before `--host` existed
    /// lack it; those servers bound every interface, so loopback reaches them.
    #[serde(default = "loopback")]
    pub host: IpAddr,
    pub grpc_port: u16,
    pub http_port: u16,
}

fn loopback() -> IpAddr {
    IpAddr::V4(Ipv4Addr::LOCALHOST)
}

fn lockfile_path() -> PathBuf {
    std::env::temp_dir().join("spindll.lock")
}

impl Lockfile {
    pub fn write(host: IpAddr, grpc_port: u16, http_port: u16) -> std::io::Result<()> {
        let lock = Lockfile {
            pid: std::process::id(),
            host,
            grpc_port,
            http_port,
        };
        let json = serde_json::to_string(&lock)
            .map_err(std::io::Error::other)?;
        std::fs::write(lockfile_path(), json)
    }

    pub fn read() -> Option<Lockfile> {
        let data = std::fs::read_to_string(lockfile_path()).ok()?;
        let lock: Lockfile = serde_json::from_str(&data).ok()?;
        if process_alive(lock.pid) {
            Some(lock)
        } else {
            std::fs::remove_file(lockfile_path()).ok();
            None
        }
    }

    /// Remove the lockfile, but only when it is ours.
    ///
    /// A second `spindll serve` that fails to bind would otherwise erase the
    /// record of the healthy server already holding the port, leaving
    /// `spindll status` reporting no server while one is serving.
    pub fn remove() {
        let ours = std::fs::read_to_string(lockfile_path())
            .ok()
            .and_then(|d| serde_json::from_str::<Lockfile>(&d).ok())
            .is_some_and(|l| l.pid == std::process::id());
        if ours {
            std::fs::remove_file(lockfile_path()).ok();
        }
    }

    /// Where a client on this machine should connect. A wildcard bind
    /// (`0.0.0.0` or `::`) is not a valid destination, so it maps to loopback
    /// of the same family; any other address is the only one the server
    /// answers on.
    pub fn connect_host(&self) -> IpAddr {
        match self.host {
            IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
            ip => ip,
        }
    }
}

#[cfg(not(target_os = "ios"))]
fn process_alive(pid: u32) -> bool {
    use sysinfo::System;
    let mut sys = System::new();
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[sysinfo::Pid::from_u32(pid)]), true);
    sys.process(sysinfo::Pid::from_u32(pid)).is_some()
}

/// iOS sandboxes other processes out of sight, and spindll runs embedded in
/// the app there, so the only server a lockfile can name is this process.
#[cfg(target_os = "ios")]
fn process_alive(pid: u32) -> bool {
    pid == std::process::id()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bound_to(host: &str) -> Lockfile {
        Lockfile { pid: 1, host: host.parse().unwrap(), grpc_port: 50051, http_port: 8080 }
    }

    #[test]
    fn lockfile_from_before_host_existed_connects_over_loopback() {
        let lock: Lockfile =
            serde_json::from_str(r#"{"pid":1,"grpc_port":50051,"http_port":8080}"#).unwrap();
        assert_eq!(lock.connect_host(), loopback());
    }

    #[test]
    fn wildcard_bind_connects_over_loopback_of_its_family() {
        assert_eq!(bound_to("0.0.0.0").connect_host(), "127.0.0.1".parse::<IpAddr>().unwrap());
        assert_eq!(bound_to("::").connect_host(), "::1".parse::<IpAddr>().unwrap());
    }

    #[test]
    fn specific_bind_connects_to_that_address() {
        assert_eq!(bound_to("127.0.0.1").connect_host(), "127.0.0.1".parse::<IpAddr>().unwrap());
        assert_eq!(bound_to("192.168.1.20").connect_host(), "192.168.1.20".parse::<IpAddr>().unwrap());
    }

    #[test]
    fn host_round_trips_through_the_lockfile_json() {
        let json = serde_json::to_string(&bound_to("::1")).unwrap();
        let back: Lockfile = serde_json::from_str(&json).unwrap();
        assert_eq!(back.host, "::1".parse::<IpAddr>().unwrap());
    }
}
