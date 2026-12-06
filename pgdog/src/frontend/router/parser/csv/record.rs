use super::super::CopyFormat;
use std::{ops::Range, str::from_utf8};

/// A complete CSV record.
#[derive(Clone, Debug)]
pub(crate) struct Record {
    /// Raw record data.
    #[debug("{:?}", from_utf8(&self.data))]
    data: Vec<u8>,
    /// Field ranges.
    fields: Vec<Range<usize>>,
    /// Delimiter.
    delimiter: char,
    /// Format used.
    format: CopyFormat,
    /// Null string.
    null_string: String,
}

impl std::fmt::Display for Record {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        for field in 0..self.len() {
            if field > 0 {
                f.write_char(self.delimiter)?;
            }
            let text = self.get(field).unwrap();
            match self.format {
                CopyFormat::Csv => {
                    if text == self.null_string {
                        f.write_str(text)?;
                    } else {
                        f.write_char('"')?;
                        if !text.contains('"') {
                            f.write_str(text)?;
                        } else {
                            for (i, part) in text.split('"').enumerate() {
                                if i > 0 {
                                    f.write_str("\"\"")?;
                                }
                                f.write_str(part)?;
                            }
                        }
                        f.write_char('"')?;
                    }
                }
                _ => f.write_str(text)?,
            }
        }
        f.write_char('\n')
    }
}

impl Record {
    /// Format a borrowed CSV/Text record directly into `out` with zero intermediate heap allocations.
    pub(crate) fn write_formatted(
        out: &mut Vec<u8>,
        data: &[u8],
        ends: &[usize],
        delimiter: char,
        format: CopyFormat,
        null_string: &str,
    ) {
        out.clear();
        let mut delim_buf = [0u8; 4];
        let delim_bytes = delimiter.encode_utf8(&mut delim_buf).as_bytes();
        let null_bytes = null_string.as_bytes();
        let mut last = 0;
        for (i, &end) in ends.iter().enumerate() {
            if i > 0 {
                out.extend_from_slice(delim_bytes);
            }
            let field = &data[last..end];
            last = end;
            match format {
                CopyFormat::Csv => {
                    if field == null_bytes {
                        out.extend_from_slice(field);
                    } else {
                        out.push(b'"');
                        if memchr::memchr(b'"', field).is_none() {
                            out.extend_from_slice(field);
                        } else {
                            let mut pos = 0;
                            while let Some(rel) = memchr::memchr(b'"', &field[pos..]) {
                                out.extend_from_slice(&field[pos..pos + rel]);
                                out.extend_from_slice(b"\"\"");
                                pos += rel + 1;
                            }
                            out.extend_from_slice(&field[pos..]);
                        }
                        out.push(b'"');
                    }
                }
                _ => out.extend_from_slice(field),
            }
        }
        out.push(b'\n');
    }

    pub(super) fn new(
        data: &[u8],
        ends: &[usize],
        delimiter: char,
        format: CopyFormat,
        null_string: &str,
    ) -> Self {
        let mut last = 0;
        let mut fields = Vec::with_capacity(ends.len());
        for e in ends {
            fields.push(last..*e);
            last = *e;
        }
        Self {
            data: data.to_vec(),
            fields,
            delimiter,
            format,
            null_string: null_string.to_owned(),
        }
    }

    /// Number of fields in the record.
    pub(crate) fn len(&self) -> usize {
        self.fields.len()
    }

    pub(crate) fn get(&self, index: usize) -> Option<&str> {
        self.fields
            .get(index)
            .cloned()
            .and_then(|range| from_utf8(&self.data[range]).ok())
    }
}
