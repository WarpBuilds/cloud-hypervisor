// Copyright © 2026 The Cloud Hypervisor Authors. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

//! Where the threads that serve virtqueues run, relative to the vCPUs.
//!
//! A queue thread that polls spends CPU time looking at its queue. That only
//! pays off when the vCPU that uses the queue can run at the same time: on a
//! host CPU of the same physical core, the two take the core from each other
//! and the guest gets slower instead of faster. So a polling queue thread is
//! put on another physical core than its vCPU, among the host CPUs the vCPUs
//! are pinned to, and does not poll where there is no such core.
//!
//! With core scheduling the kernel never runs a queue thread and a vCPU on
//! the same physical core at once, because only the vCPUs carry the cookie.
//! A queue thread is then placed in the same way, but polls only on a core
//! that no vCPU is pinned to.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::read_to_string;

use virtio_devices::{QueueThreadPlacement, QueueThreadPlacer};
use vm_device::interrupt::MsiIrqSourceConfig;

use crate::vm_config::{CoreScheduling, CpusConfig};

/// A physical core of the host: package and core number.
type HostCore = (u32, u32);

pub(crate) struct VcpuAwareQueuePlacer {
    /// Host CPUs of every pinned vCPU.
    vcpu_host_cpus: BTreeMap<u32, Box<[usize]>>,
    /// vCPU of every APIC ID.
    apic_vcpus: BTreeMap<u32, u32>,
    /// Physical core of every host CPU of interest, where it could be read.
    host_cores: BTreeMap<usize, HostCore>,
    /// Host CPUs of the pinned vCPUs, by physical core.
    vm_cores: BTreeMap<HostCore, Vec<usize>>,
    /// Whether the vCPUs carry a core scheduling cookie of their own.
    core_scheduling: bool,
}

fn read_host_core(host_cpu: usize) -> Option<HostCore> {
    let read = |name: &str| -> Option<u32> {
        read_to_string(format!(
            "/sys/devices/system/cpu/cpu{host_cpu}/topology/{name}"
        ))
        .ok()?
        .trim()
        .parse()
        .ok()
    };

    Some((read("physical_package_id")?, read("core_id")?))
}

#[cfg(target_arch = "x86_64")]
fn apic_id(vcpu: u32, cpus: &CpusConfig) -> u32 {
    let topology = cpus.topology.as_ref().map(|t| {
        (
            t.threads_per_core,
            t.cores_per_die,
            t.dies_per_package,
            t.packages,
        )
    });

    arch::x86_64::get_x2apic_id(vcpu, topology)
}

/// The APIC ID an MSI message is sent to, when it names a single one.
#[cfg(target_arch = "x86_64")]
fn msi_destination(msi: &MsiIrqSourceConfig) -> Option<u32> {
    const MSI_ADDR_DEST_MODE_LOGICAL: u32 = 1 << 2;
    // Set when the address holds an interrupt remapping handle instead.
    const MSI_ADDR_REMAPPABLE: u32 = 1 << 4;

    if msi.low_addr >> 20 != 0xfee || msi.low_addr & MSI_ADDR_REMAPPABLE != 0 {
        return None;
    }
    // Bits 12-19 of the address, extended by bits 8-31 of the high address,
    // which is where KVM_X2APIC_API_USE_32BIT_IDS puts the rest of an ID.
    let destination = ((msi.low_addr >> 12) & 0xff) | (msi.high_addr & 0xffff_ff00);
    if msi.low_addr & MSI_ADDR_DEST_MODE_LOGICAL == 0 {
        return Some(destination);
    }
    // A logical destination is a set of CPUs of one cluster: bit `n` of
    // cluster `c` is APIC ID `c * 16 + n`. The flat xAPIC model is cluster 0.
    let cluster = destination >> 16;
    let members = destination & 0xffff;

    members
        .is_power_of_two()
        .then(|| (cluster << 4) | members.trailing_zeros())
}

impl VcpuAwareQueuePlacer {
    /// `extra_host_cpus` are host CPUs that queue threads can be configured
    /// to run on. Their physical core is read here because a queue thread
    /// cannot do it once it runs.
    pub(crate) fn new(cpus: &CpusConfig, extra_host_cpus: impl IntoIterator<Item = usize>) -> Self {
        let vcpu_host_cpus: BTreeMap<u32, Box<[usize]>> = cpus
            .affinity
            .iter()
            .map(|a| (a.vcpu, a.host_cpus.clone()))
            .collect();
        #[cfg(target_arch = "x86_64")]
        let apic_vcpus = (0..cpus.max_vcpus)
            .map(|vcpu| (apic_id(vcpu, cpus), vcpu))
            .collect();
        #[cfg(not(target_arch = "x86_64"))]
        let apic_vcpus = BTreeMap::new();
        let host_cores = vcpu_host_cpus
            .values()
            .flat_map(|host_cpus| host_cpus.iter().copied())
            .chain(extra_host_cpus)
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .filter_map(|host_cpu| Some((host_cpu, read_host_core(host_cpu)?)))
            .collect();

        Self::from_parts(
            vcpu_host_cpus,
            apic_vcpus,
            host_cores,
            cpus.core_scheduling != CoreScheduling::Off,
        )
    }

    fn from_parts(
        vcpu_host_cpus: BTreeMap<u32, Box<[usize]>>,
        apic_vcpus: BTreeMap<u32, u32>,
        host_cores: BTreeMap<usize, HostCore>,
        core_scheduling: bool,
    ) -> Self {
        let mut vm_cores: BTreeMap<HostCore, Vec<usize>> = BTreeMap::new();
        let vm_host_cpus: BTreeSet<usize> = vcpu_host_cpus
            .values()
            .flat_map(|host_cpus| host_cpus.iter().copied())
            .collect();
        for host_cpu in vm_host_cpus {
            if let Some(core) = host_cores.get(&host_cpu) {
                vm_cores.entry(*core).or_default().push(host_cpu);
            }
        }

        Self {
            vcpu_host_cpus,
            apic_vcpus,
            host_cores,
            vm_cores,
            core_scheduling,
        }
    }

    /// The vCPU a queue interrupt goes to, which is the one using the queue.
    fn interrupt_vcpu(&self, msi: &MsiIrqSourceConfig) -> Option<u32> {
        #[cfg(target_arch = "x86_64")]
        return self.apic_vcpus.get(&msi_destination(msi)?).copied();
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = msi;
            None
        }
    }

    /// Whether a thread on `a` and one on `b` can end up on the same physical
    /// core. A host CPU whose core is not known counts as shared.
    fn share_a_core(&self, a: &[usize], b: &[usize]) -> bool {
        let cores = |host_cpus: &[usize]| -> Option<BTreeSet<HostCore>> {
            host_cpus
                .iter()
                .map(|host_cpu| self.host_cores.get(host_cpu).copied())
                .collect()
        };

        match (cores(a), cores(b)) {
            (Some(a), Some(b)) => !a.is_disjoint(&b),
            _ => true,
        }
    }

    /// Whether a thread on `host_cpus` can end up on the physical core of any
    /// pinned vCPU.
    fn share_a_vcpu_core(&self, host_cpus: &[usize]) -> bool {
        self.vcpu_host_cpus
            .values()
            .any(|vcpu_host_cpus| self.share_a_core(host_cpus, vcpu_host_cpus))
    }

    /// A host CPU of the VM on another physical core than `vcpu_host_cpus`.
    ///
    /// The core is taken half way round the cores of the VM, and the host CPU
    /// at the same position in it, so the queue threads of a VM spread evenly
    /// over its host CPUs.
    fn other_core_cpu(&self, vcpu_host_cpus: &[usize]) -> Option<usize> {
        let vcpu_cores: BTreeSet<HostCore> = vcpu_host_cpus
            .iter()
            .map(|host_cpu| self.host_cores.get(host_cpu).copied())
            .collect::<Option<_>>()?;
        let cores: Vec<(&HostCore, &Vec<usize>)> = self.vm_cores.iter().collect();
        let first = cores
            .iter()
            .position(|(core, _)| vcpu_cores.contains(*core))?;
        let position = cores[first]
            .1
            .iter()
            .position(|host_cpu| vcpu_host_cpus.contains(host_cpu))
            .unwrap_or(0);

        (0..cores.len())
            .map(|step| cores[(first + cores.len().div_ceil(2) + step) % cores.len()])
            .find(|(core, _)| !vcpu_cores.contains(*core))
            .map(|(_, host_cpus)| host_cpus[position % host_cpus.len()])
    }
}

impl VcpuAwareQueuePlacer {
    /// A host CPU of the VM that `vcpu_host_cpus` does not hold, for a VM
    /// without a second core: the nearest one above, wrapping round, so the
    /// queue threads of a VM spread over its host CPUs.
    fn other_cpu(&self, vcpu_host_cpus: &[usize]) -> Option<usize> {
        let vm_host_cpus: BTreeSet<usize> = self
            .vcpu_host_cpus
            .values()
            .flat_map(|host_cpus| host_cpus.iter().copied())
            .filter(|host_cpu| !vcpu_host_cpus.contains(host_cpu))
            .collect();
        let above = vcpu_host_cpus.iter().max()?;

        vm_host_cpus
            .range(above..)
            .next()
            .or_else(|| vm_host_cpus.first())
            .copied()
    }
}

impl QueueThreadPlacer for VcpuAwareQueuePlacer {
    fn place(
        &self,
        queue_index: u16,
        msi: Option<MsiIrqSourceConfig>,
        host_cpus: Option<&[usize]>,
    ) -> QueueThreadPlacement {
        // Without pinned vCPUs the host scheduler keeps the threads apart.
        if self.vcpu_host_cpus.is_empty() {
            return QueueThreadPlacement {
                host_cpus: host_cpus.map(Into::into),
                poll: true,
            };
        }

        // Host CPUs of the vCPU that uses the queue: none when that vCPU is
        // not pinned, `None` while the vCPU is not known.
        let vcpu_host_cpus: Option<&[usize]> = msi
            .and_then(|msi| self.interrupt_vcpu(&msi))
            .map(|vcpu| self.vcpu_host_cpus.get(&vcpu).map_or(&[][..], |c| &c[..]));

        match (host_cpus, vcpu_host_cpus) {
            // The configuration says where the thread runs.
            (Some(host_cpus), Some(vcpu_host_cpus)) if !self.core_scheduling => {
                QueueThreadPlacement {
                    host_cpus: Some(host_cpus.into()),
                    poll: !self.share_a_core(host_cpus, vcpu_host_cpus),
                }
            }
            (Some(host_cpus), _) => QueueThreadPlacement {
                host_cpus: Some(host_cpus.into()),
                poll: !self.share_a_vcpu_core(host_cpus),
            },
            (None, Some([])) => QueueThreadPlacement {
                host_cpus: None,
                poll: true,
            },
            // Another core of the VM, which is where the thread disturbs its
            // vCPU least. It polls there unless core scheduling keeps it from
            // running next to the vCPUs of that core.
            (None, Some(vcpu_host_cpus)) => match self.other_core_cpu(vcpu_host_cpus) {
                Some(host_cpu) => QueueThreadPlacement {
                    host_cpus: Some([host_cpu].into()),
                    poll: !self.core_scheduling,
                },
                // A VM with a single core gets no polling. Its thread runs on
                // another host CPU than its vCPU where there is one, so the
                // two do not wait for each other, which core scheduling would
                // make them do anyway.
                None => QueueThreadPlacement {
                    host_cpus: Some(
                        self.other_cpu(vcpu_host_cpus)
                            .filter(|_| !self.core_scheduling)
                            .map_or_else(|| vcpu_host_cpus.into(), |host_cpu| [host_cpu].into()),
                    ),
                    poll: false,
                },
            },
            // Until the guest says which vCPU uses the queue, run with the
            // vCPU of the same number, as a guest without a preference does.
            (None, None) => QueueThreadPlacement {
                host_cpus: self
                    .vcpu_host_cpus
                    .values()
                    .nth(queue_index as usize % self.vcpu_host_cpus.len())
                    .cloned(),
                poll: false,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A host with 2 threads per core: host CPUs `n` and `n + 16` are core `n`.
    fn placer(vcpu_host_cpus: &[(u32, &[usize])]) -> VcpuAwareQueuePlacer {
        placer_with(vcpu_host_cpus, false)
    }

    fn placer_with(
        vcpu_host_cpus: &[(u32, &[usize])],
        core_scheduling: bool,
    ) -> VcpuAwareQueuePlacer {
        VcpuAwareQueuePlacer::from_parts(
            vcpu_host_cpus
                .iter()
                .map(|(vcpu, host_cpus)| (*vcpu, (*host_cpus).into()))
                .collect(),
            (0..32).map(|vcpu| (vcpu, vcpu)).collect(),
            (0..32).map(|cpu| (cpu, (0, (cpu % 16) as u32))).collect(),
            core_scheduling,
        )
    }

    // The MSI message of an interrupt sent to one APIC ID, physical mode.
    fn msi_to(apic_id: u32) -> Option<MsiIrqSourceConfig> {
        Some(MsiIrqSourceConfig {
            high_addr: 0,
            low_addr: 0xfee0_0000 | (apic_id << 12),
            data: 0x41,
            devid: 0,
        })
    }

    fn placement(host_cpus: Option<&[usize]>, poll: bool) -> QueueThreadPlacement {
        QueueThreadPlacement {
            host_cpus: host_cpus.map(Into::into),
            poll,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn msi_destination_reads_every_format() {
        let msi = |low_addr, high_addr| MsiIrqSourceConfig {
            high_addr,
            low_addr,
            data: 0,
            devid: 0,
        };

        // Physical mode, with and without the upper bits of the ID.
        assert_eq!(msi_destination(&msi(0xfee0_3000, 0)), Some(3));
        assert_eq!(msi_destination(&msi(0xfee2_c000, 0x100)), Some(0x12c));
        // Logical mode: one CPU of a cluster.
        assert_eq!(msi_destination(&msi(0xfee0_8004, 0)), Some(3));
        assert_eq!(msi_destination(&msi(0xfee0_4004, 0x0001_0000)), Some(18));
        // Logical mode with several CPUs names no single one.
        assert_eq!(msi_destination(&msi(0xfee0_c004, 0)), None);
        // Remappable format and an address that is no MSI address.
        assert_eq!(msi_destination(&msi(0xfee0_3010, 0)), None);
        assert_eq!(msi_destination(&msi(0, 0)), None);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn thread_goes_to_another_core_of_the_vm() {
        // 4 vCPUs on 2 cores: host CPUs 2 and 18, 3 and 19.
        let p = placer(&[(0, &[2]), (1, &[18]), (2, &[3]), (3, &[19])]);

        // Whatever queue a vCPU uses, its thread runs on the other core.
        assert_eq!(p.place(0, msi_to(1), None), placement(Some(&[19]), true));
        assert_eq!(p.place(1, msi_to(3), None), placement(Some(&[18]), true));
        assert_eq!(p.place(2, msi_to(2), None), placement(Some(&[2]), true));
        assert_eq!(p.place(3, msi_to(0), None), placement(Some(&[3]), true));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn threads_spread_evenly_over_a_large_vm() {
        // 16 vCPUs on 8 cores.
        let pins: Vec<(u32, [usize; 1])> = (0..16)
            .map(|vcpu| (vcpu, [1 + (vcpu as usize / 2) + 16 * (vcpu as usize % 2)]))
            .collect();
        let pins: Vec<(u32, &[usize])> = pins.iter().map(|(v, c)| (*v, &c[..])).collect();
        let p = placer(&pins);

        let mut used = BTreeSet::new();
        for vcpu in 0..16 {
            let placement = p.place(0, msi_to(vcpu), None);
            let host_cpus = placement.host_cpus.unwrap();
            assert!(placement.poll);
            assert!(!p.share_a_core(&host_cpus, pins[vcpu as usize].1));
            used.insert(host_cpus[0]);
        }
        // One queue thread on every host CPU of the VM.
        assert_eq!(used.len(), 16);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn single_core_vm_does_not_poll() {
        let p = placer(&[(0, &[2]), (1, &[18])]);

        // No polling, and the thread on the other host CPU of the core.
        assert_eq!(p.place(0, msi_to(1), None), placement(Some(&[2]), false));
        assert_eq!(p.place(1, msi_to(0), None), placement(Some(&[18]), false));

        // A VM with a single host CPU has nowhere else to go.
        let p = placer(&[(0, &[2])]);
        assert_eq!(p.place(0, msi_to(0), None), placement(Some(&[2]), false));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn configured_host_cpus_are_kept() {
        let p = placer(&[(0, &[2]), (1, &[18]), (2, &[3]), (3, &[19])]);

        // On the core of the vCPU: no polling. On another core: polling.
        assert_eq!(
            p.place(0, msi_to(0), Some(&[18])),
            placement(Some(&[18]), false)
        );
        assert_eq!(
            p.place(0, msi_to(0), Some(&[19])),
            placement(Some(&[19]), true)
        );
        // On a core no vCPU uses, the vCPU does not matter.
        assert_eq!(p.place(0, None, Some(&[5])), placement(Some(&[5]), true));
        assert_eq!(p.place(0, None, Some(&[3])), placement(Some(&[3]), false));
    }

    #[test]
    fn unknown_vcpu_runs_with_the_vcpu_of_the_same_number() {
        let p = placer(&[(0, &[2]), (1, &[18]), (2, &[3]), (3, &[19])]);

        assert_eq!(p.place(1, None, None), placement(Some(&[18]), false));
        assert_eq!(p.place(5, None, None), placement(Some(&[18]), false));
    }

    #[test]
    fn unpinned_vcpus_leave_the_thread_to_the_scheduler() {
        let p = placer(&[]);

        assert_eq!(p.place(0, msi_to(0), None), placement(None, true));
        assert_eq!(p.place(0, None, Some(&[4])), placement(Some(&[4]), true));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn unpinned_vcpu_of_a_partly_pinned_vm() {
        let p = placer(&[(0, &[2]), (1, &[18])]);

        assert_eq!(p.place(0, msi_to(2), None), placement(None, true));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn core_scheduling_places_the_thread_without_polling() {
        let p = placer_with(&[(0, &[2]), (1, &[18]), (2, &[3]), (3, &[19])], true);

        // Next to a vCPU the thread would not run while that vCPU does.
        assert_eq!(p.place(0, msi_to(1), None), placement(Some(&[19]), false));
        assert_eq!(
            p.place(0, msi_to(1), Some(&[19])),
            placement(Some(&[19]), false)
        );
        // A core without vCPUs is fine.
        assert_eq!(
            p.place(0, msi_to(1), Some(&[5])),
            placement(Some(&[5]), true)
        );

        // A VM with a single core: the thread stays with its vCPU.
        let p = placer_with(&[(0, &[2]), (1, &[18])], true);
        assert_eq!(p.place(0, msi_to(1), None), placement(Some(&[18]), false));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn unknown_host_layout_does_not_poll() {
        // The physical core of host CPUs 40 and 41 could not be read.
        let p = placer(&[(0, &[40]), (1, &[41])]);

        assert_eq!(p.place(0, msi_to(0), None), placement(Some(&[41]), false));
        assert_eq!(
            p.place(0, msi_to(0), Some(&[41])),
            placement(Some(&[41]), false)
        );
    }
}
