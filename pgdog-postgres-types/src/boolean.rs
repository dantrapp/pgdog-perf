use super::*;
use bytes::{Buf, Bytes};

impl FromDataType for bool {
    fn decode(mut bytes: &[u8], encoding: Format) -> Result<Self, Error> {
        if bytes.is_empty() {
            return Err(Error::NotBoolean);
        }
        match encoding {
            Format::Text => match bytes {
                b"t" => Ok(true),
                b"f" => Ok(false),
                _ => {
                    std::str::from_utf8(bytes)?;
                    Err(Error::NotBoolean)
                }
            },

            Format::Binary => match bytes.get_u8() {
                1 => Ok(true),
                0 => Ok(false),
                _ => Err(Error::NotBoolean),
            },
        }
    }

    fn encode(&self, encoding: Format) -> Result<Bytes, Error> {
        match encoding {
            Format::Binary => match *self {
                true => Ok(Bytes::from_static(&[1_u8])),
                false => Ok(Bytes::from_static(&[0_u8])),
            },

            Format::Text => match *self {
                true => Ok(Bytes::from_static(b"t")),
                false => Ok(Bytes::from_static(b"f")),
            },
        }
    }
}
