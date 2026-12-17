# Vulnerability Management SME, Quantum Safety Programme

## About the programme

HSBC's Quantum Safety Programme is moving the bank to post-quantum cryptography (PQC) so that customer data, payments and core services stay secure against quantum-enabled attacks. The risk is current, not future: adversaries can capture encrypted traffic today and decrypt it once a cryptographically relevant quantum computer exists. Cryptographic migrations at this scale also take many years, so the work has to start well before the threat arrives.

The programme's targets are the NIST PQC standards (FIPS 203, 204, 205) and transition guidance (NIST IR 8547), and the UK NCSC migration milestones. It also tracks supervisory expectations across HSBC's markets, including HKMA, MAS, RBI, the PRA and EU bodies.

The programme runs as one chain: discover and inventory cryptography, assess the risk, remediate, verify, and leave the bank crypto-agile so future algorithm changes are routine. Discovery and inventory (D&I) is under way. The programme now needs specialists to turn its output into prioritised, actionable remediation and to drive it to closure with IT Service Owners (ITSOs).

## Role purpose

You own the lifecycle of quantum-vulnerable cryptography findings, from scan to verified fix. The process does not exist yet, so you will design it, run it, and make it part of how the bank manages vulnerabilities. Success is measured in services that are provably quantum safe, not in findings raised.

## What you will do

### Design the quantum vulnerability management framework

- Define a finding taxonomy that separates:
  - quantum-broken public-key cryptography (RSA, Diffie-Hellman, DSA, ECDH, ECDSA, EdDSA), split by key establishment and digital signature use
  - quantum-weakened symmetric and hash primitives (AES-128, 3DES, SHA-1, MD5, short MACs)
  - legacy protocols and cipher suites (TLS 1.0 to 1.2 without forward secrecy, IKEv1, weak SSH key exchange)
  - agility and hygiene defects (hard-coded algorithms or keys, long-lived certificates, unmanaged keys)
  - opaque cryptography inside vendor products and appliances
- Build a severity model for findings that have no CVE. Base it on Mosca's inequality: how long the data must stay secret, plus how long migration takes, against when a quantum attack becomes feasible.
- Set remediation SLAs per severity, with key establishment ahead of signatures where harvest-now-decrypt-later exposure exists.
- Define the exception route: time-bound risk acceptance, required compensating controls, and expiry reviews.
- Integrate all of this with the bank's existing vulnerability, change and operational risk processes rather than running a parallel one.

### Run and tune discovery and scanning

- Operate cryptographic discovery using complementary methods:
  - active scanning of TLS, SSH and IPsec endpoints
  - passive network analysis of negotiated algorithms
  - host and filesystem scans for keys, certificates and keystores
  - static, binary and dependency analysis of code and libraries
  - API enumeration of cloud key management and managed services
  - HSM, key management and certificate lifecycle inventories
- Cover on-premise, cloud, mainframe and midrange, containers, CI/CD pipelines and end-user channels.
- Evaluate and help select tooling, as the programme's toolset is not yet fixed.
- Contribute to the cryptographic inventory and cryptographic bill of materials (CBOM), reconciled to the CMDB so every finding has a named ITSO.

### Triage and prioritise

- Validate findings, remove false positives, and de-duplicate across tools and layers.
- Rank on harvest-now-decrypt-later exposure, data sensitivity and confidentiality lifetime, external exposure, business criticality, migration complexity, vendor readiness and regulatory dates.
- Identify shared root causes. A fix at a load balancer, API gateway, service mesh, base image or shared library can close findings across hundreds of services.
- Sequence remediation around dependencies: PKI, HSM and key management readiness before the applications that rely on them.

### Produce actionable remediation

- Write remediation items that state the fix, owner, prerequisite, acceptance test and rollback. Typical fixes include:
  - hybrid key establishment in TLS 1.3 (for example X25519 with ML-KEM)
  - ML-KEM for key encapsulation, and ML-DSA or SLH-DSA for signatures
  - stateful hash-based signatures (LMS, XMSS) for firmware and code signing
  - uplift to AES-256 and SHA-384 or stronger
  - cryptographic library, runtime and HSM firmware upgrades
  - certificate re-issuance and migration to PQC-capable hierarchies
  - refactoring hard-coded cryptography behind agile, configuration-driven interfaces
- Flag operational side effects for teams to test: larger keys and signatures, handshake size, latency, HSM capacity and interoperability with partners.
- Align every pattern with the bank's cryptography standards and architecture teams.

### Drive closure with ITSOs

- Raise and brief remediation items, run clinics, chase progress and escalate blockers.
- Verify fixes by re-scan and close with evidence.
- Prevent regression through pipeline gates and policy checks that block new use of vulnerable cryptography.

### Manage third-party exposure

- Track vendor, SaaS and appliance products that embed vulnerable cryptography.
- Obtain supplier PQC roadmaps and feed requirements into procurement and contract renewal.
- Record compensating controls where a supplier cannot yet remediate.

### Measure and report

- Publish scan coverage, findings by class and severity, ageing, SLA adherence, exception volumes and burn-down.
- Provide evidence packs for programme governance, internal audit and regulators.

## Who you will work with

ITSOs and application teams, the D&I team, the threat modelling SME, cryptography and PKI engineering, security architecture, third-party risk, operational risk and internal audit.

## What you bring

- Mid-to-senior experience in cyber security, with substantial time running vulnerability management at enterprise scale.
- Strong applied cryptography: PKI, TLS, SSH, IPsec, symmetric and asymmetric algorithms, key management and HSMs.
- Working knowledge of ML-KEM, ML-DSA, SLH-DSA, hybrid schemes, crypto-agility, and the Shor and Grover threat models.
- Hands-on use of vulnerability scanners, SAST and SCA, and certificate discovery.
- Scripting (Python, SQL) to correlate and analyse large finding sets across tools.
- Experience building or adapting a risk scoring model, and defending it to risk and audit functions.
- A record of getting busy service owners to fix things, and of writing guidance engineers can act on.
- Comfort working where process, tooling and standards are still being defined.

## Desirable

- Cryptographic discovery or CBOM (CycloneDX) experience, and certificate lifecycle management.
- Experience with a large-scale cryptographic migration, such as SHA-1 retirement or TLS 1.0 and 1.1 decommissioning.
- Financial services background, including payments cryptography and mainframe.
- CISSP, CISM or equivalent.

## Success in the first six months

- The framework, taxonomy, severity model and SLAs are approved and in use.
- D&I findings flow into one tracked backlog with a named owner each.
- Remediation guidance exists for the most common finding types.
- Shared root-cause fixes are identified and scheduled with platform owners.
- The first high-priority services are remediated and verified by re-scan.
- Governance receives a regular, trusted view of quantum exposure and progress.
