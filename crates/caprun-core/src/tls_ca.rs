use axum_server::tls_rustls::RustlsConfig;
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose,
    IsCa, Issuer, KeyPair, KeyUsagePurpose,
};
use std::fs;
use std::net::UdpSocket;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TlsBundle {
    pub ca_pem: String,
    pub fullchain_pem: String,
    pub key_pem: String,
    pub lan_ip: String,
    pub https_port: u16,
}

impl TlsBundle {
    pub fn load_or_generate(cert_dir: &Path, cn: &str, https_port: u16) -> Result<Self, String> {
        fs::create_dir_all(cert_dir).map_err(|e| format!("cert dir error: {e}"))?;
        let lan_ip = detect_lan_ip().unwrap_or_else(|| "127.0.0.1".into());
        let ca_cert_path = cert_dir.join("ca.pem");
        let ca_key_path = cert_dir.join("ca-key.pem");
        let leaf_cert_path = cert_dir.join("server-fullchain.pem");
        let leaf_key_path = cert_dir.join("server-key.pem");
        let ip_stamp_path = cert_dir.join("last-lan-ip.txt");

        let last_ip = fs::read_to_string(&ip_stamp_path).unwrap_or_default();
        if ca_cert_path.is_file()
            && ca_key_path.is_file()
            && leaf_cert_path.is_file()
            && leaf_key_path.is_file()
            && last_ip.trim() == lan_ip
        {
            return Ok(Self {
                ca_pem: fs::read_to_string(&ca_cert_path).map_err(|e| e.to_string())?,
                fullchain_pem: fs::read_to_string(&leaf_cert_path).map_err(|e| e.to_string())?,
                key_pem: fs::read_to_string(&leaf_key_path).map_err(|e| e.to_string())?,
                lan_ip,
                https_port,
            });
        }

        let mut ca_params = CertificateParams::default();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        ca_params.key_usages = vec![
            KeyUsagePurpose::KeyCertSign,
            KeyUsagePurpose::CrlSign,
            KeyUsagePurpose::DigitalSignature,
        ];
        let mut ca_dn = DistinguishedName::new();
        ca_dn.push(DnType::CommonName, format!("{cn} Local Root CA"));
        ca_params.distinguished_name = ca_dn;

        let ca_key = KeyPair::generate().map_err(|e| format!("CA keygen: {e}"))?;
        let ca_cert = ca_params.self_signed(&ca_key).map_err(|e| format!("CA sign: {e}"))?;
        let ca_pem = ca_cert.pem();

        let mut sans = vec!["localhost".to_string(), "127.0.0.1".to_string()];
        if !sans.contains(&lan_ip) {
            sans.push(lan_ip.clone());
        }
        let mut leaf_params = CertificateParams::new(sans).map_err(|e| format!("Leaf params: {e}"))?;
        leaf_params.is_ca = IsCa::NoCa;
        leaf_params.key_usages = vec![KeyUsagePurpose::DigitalSignature, KeyUsagePurpose::KeyEncipherment];
        leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let mut leaf_dn = DistinguishedName::new();
        leaf_dn.push(DnType::CommonName, cn);
        leaf_params.distinguished_name = leaf_dn;

        let leaf_key = KeyPair::generate().map_err(|e| format!("Leaf keygen: {e}"))?;
        let issuer = Issuer::new(ca_params, &ca_key);
        let leaf_cert = leaf_params.signed_by(&leaf_key, &issuer).map_err(|e| format!("Leaf sign: {e}"))?;

        let fullchain_pem = format!("{}\n{}", leaf_cert.pem(), ca_pem);
        let key_pem = leaf_key.serialize_pem();

        fs::write(&ca_cert_path, &ca_pem).map_err(|e| e.to_string())?;
        fs::write(&ca_key_path, ca_key.serialize_pem()).map_err(|e| e.to_string())?;
        fs::write(&leaf_cert_path, &fullchain_pem).map_err(|e| e.to_string())?;
        fs::write(&leaf_key_path, &key_pem).map_err(|e| e.to_string())?;
        fs::write(&ip_stamp_path, &lan_ip).map_err(|e| e.to_string())?;

        Ok(Self { ca_pem, fullchain_pem, key_pem, lan_ip, https_port })
    }

    pub async fn rustls_config(&self) -> Result<RustlsConfig, String> {
        let _ = rustls::crypto::ring::default_provider().install_default();
        RustlsConfig::from_pem(
            self.fullchain_pem.as_bytes().to_vec(),
            self.key_pem.as_bytes().to_vec(),
        )
        .await
        .map_err(|e| format!("RustlsConfig error: {e}"))
    }
}

pub fn detect_lan_ip() -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    Some(sock.local_addr().ok()?.ip().to_string())
}
