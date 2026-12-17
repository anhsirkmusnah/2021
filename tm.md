# Threat Modelling SME, Quantum Safety Programme

## About the programme

HSBC's Quantum Safety Programme is moving the bank to post-quantum cryptography (PQC) so that customer data, payments and core services stay secure against quantum-enabled attacks. The risk is current, not future: adversaries can capture encrypted traffic today and decrypt it once a cryptographically relevant quantum computer exists. Cryptographic migrations at this scale also take many years, so the work has to start well before the threat arrives.

The programme's targets are the NIST PQC standards (FIPS 203, 204, 205) and transition guidance (NIST IR 8547), and the UK NCSC migration milestones. It also tracks supervisory expectations across HSBC's markets, including HKMA, MAS, RBI, the PRA and EU bodies.

The programme runs as one chain: discover and inventory cryptography, assess the risk, remediate, verify, and leave the bank crypto-agile so future algorithm changes are routine. Discovery and inventory (D&I) is under way. The programme now needs specialists to turn its output into prioritised, actionable remediation and to drive it to closure with IT Service Owners (ITSOs).

## Role purpose

You create HSBC's quantum threat modelling methodology and apply it across the bank. Your models show where quantum risk is highest, why, and what each team must do about it. They give the programme a defensible basis for what to fix first.

## What you will do

### Create the quantum threat modelling methodology

- Extend established methods (STRIDE, PASTA, attack trees) into a repeatable process:
  1. identify assets and data, with classification and confidentiality lifetime
  2. map cryptographic dependencies, data flows and trust boundaries
  3. enumerate quantum threats from a maintained library
  4. score the risk
  5. define mitigations and security requirements
  6. validate that mitigations are delivered
- Define adversary profiles and planning scenarios, including state-level actors collecting traffic now and differing assumptions on when quantum capability arrives.
- Build a scoring model based on Mosca's inequality and aligned to the bank's risk taxonomy and control library.
- Publish templates, worked examples and guidance so other teams can apply the method consistently.

### Build and maintain the quantum threat library

- Confidentiality threats:
  - harvest-now-decrypt-later capture of data in transit
  - exposure of backups, archives and long-retention records
  - symmetric data keys wrapped or exchanged under quantum-vulnerable public keys
- Integrity and authenticity threats:
  - trust-now-forge-later attacks on signatures, certificates and roots of trust
  - forged code signing, firmware and software updates
  - loss of non-repudiation for long-lived signed transactions and legal records
  - compromise of signed tokens and federation (SAML, OIDC, JWT) and Kerberos key exchange
- Algorithmic threats: Shor's algorithm against public-key cryptography, and Grover's against symmetric and hash functions.
- Migration-phase threats:
  - downgrade and negotiation attacks in mixed estates
  - hybrid scheme misconfiguration
  - immature PQC implementations and side channels
  - availability impact from larger keys, signatures and handshakes
  - interoperability failures with partners and legacy platforms
- Crypto-agility gaps: hard-coded algorithms, fixed key sizes in protocols and data formats, and undocumented cryptography.

### Model at four levels

- **Applications and services.** Prioritised by data sensitivity, exposure and criticality.
- **Reusable architecture patterns.** Internet-facing channels, API gateways and partner APIs, service-to-service TLS, messaging and event streaming, file transfer, database and backup encryption, identity federation, and CI/CD with code signing.
- **Core cryptographic services.** PKI hierarchies, HSMs, key management, secrets management and tokenisation.
- **Third-party integrations.** Payment schemes, financial messaging networks, cloud providers, SaaS and partner connections.

### Ground models in evidence

- Use the D&I inventory and cryptographic bill of materials (CBOM) to confirm what cryptography is deployed, not what is assumed.
- Feed inventory gaps and unexpected findings back to the D&I team.

### Turn threats into actions

- Produce prioritised mitigations and security requirements that ITSOs, architects and developers can implement.
- Specify target states: hybrid or PQC key establishment, PQC signatures, stronger symmetric parameters, and migration of trust anchors.
- Define compensating controls where PQC is not yet available, such as reduced data retention, additional encryption layers or network isolation.
- Set crypto-agility design principles: abstract cryptography behind services, make algorithms configurable, and negotiate rather than hard-code.
- Write abuse cases and test cases so mitigations can be verified.
- State residual risk clearly to support risk acceptance decisions.

### Engage and follow through

- Run threat modelling workshops with ITSOs, architects and engineers.
- Chase until mitigations are accepted, planned and delivered, and escalate where they stall.

### Scale and embed the practice

- Publish pattern-level models that teams inherit rather than rebuild.
- Train security champions and architects to run quantum threat models themselves.
- Embed quantum threat modelling in architecture review, the SDLC and change gates, so new builds are quantum safe by design.

### Report and stay current

- Report threat model coverage, risk posture and mitigation progress to programme governance, audit and regulators.
- Track NIST, NCSC, IETF and ETSI output and progress in quantum computing and cryptanalysis, and update the methodology and library.

## Who you will work with

ITSOs and application teams, security and enterprise architecture, the D&I team, the vulnerability management SME, cryptography and PKI engineering, third-party risk, operational risk and internal audit.

## What you bring

- Mid-to-senior experience in security architecture or application security, with substantial threat modelling of complex enterprise systems.
- Fluency in at least one formal method and the judgement to adapt it.
- Strong applied cryptography: how protocols, PKI, key hierarchies and tokens work, and how they fail.
- Working knowledge of the NIST PQC standards, hybrid approaches, crypto-agility and quantum attack models.
- Architectural breadth across cloud, APIs, microservices, legacy platforms and third-party connectivity.
- The ability to turn a threat into a requirement an engineer can build and a tester can verify.
- The ability to explain quantum risk to non-specialists and hold your position with senior stakeholders.
- Comfort creating structure where no methodology or precedent exists.

## Desirable

- Experience building a threat modelling methodology or practice from scratch.
- Threat modelling tooling, threat-modelling-as-code, and secure-by-design or SDLC integration work.
- Financial services background, especially payments and data retention rules.
- CISSP, CSSLP, SABSA or equivalent.

## Success in the first six months

- The methodology, threat library, scoring model and templates are published and approved.
- Threat models are complete for the core cryptographic services and the first priority applications.
- Reusable pattern models cover the most common architectures.
- Mitigations from completed models are owned and scheduled by ITSOs.
- Quantum threat modelling is a defined step in architecture review for new builds.
