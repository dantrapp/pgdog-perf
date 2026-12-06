//! Buffer messages to sort and aggregate them
//! once we received all of them from the servers.

use std::{
    cmp::Ordering,
    collections::{HashSet, VecDeque},
};

use crate::{
    frontend::router::parser::{
        Aggregate, Limit, OrderBy,
        rewrite::statement::{distinct_on::DistinctColumn, projection::ProjectionRewritePlan},
    },
    net::{
        Decoder,
        messages::{DataRow, FromBytes, Message, Protocol, ToBytes, Vector},
    },
};

use pgdog_postgres_types::Datum;

use super::Aggregates;

pub(crate) mod having;

use having::HavingInputs;

/// Sort and aggregate rows received from multiple shards.
#[derive(Default, Debug, Clone)]
pub(super) struct Buffer {
    buffer: VecDeque<DataRow>,
    full: bool,
    distinct: HashSet<DataRow>,
}

impl Buffer {
    /// Add message to buffer.
    pub(super) fn add(&mut self, message: Message) -> Result<(), super::Error> {
        let dr = DataRow::from_bytes(message.to_bytes())?;

        self.buffer.push_back(dr);

        Ok(())
    }

    /// Mark the buffer as full. It will start returning messages now.
    /// Caller is responsible for sorting the buffer if needed.
    pub(super) fn mark_full(&mut self) {
        self.full = true;
    }

    /// Sort the buffer in specified order, using the decoder to convert
    /// Postgres column values to Rust values we can sort.
    pub(super) fn sort(&mut self, columns: &[OrderBy], decoder: &Decoder) {
        self.sort_with_limit(columns, decoder, None);
    }

    /// Sort the buffer, optionally retaining only the first `keep_first` rows
    /// (`offset + limit`) via `select_nth_unstable_by` before ordering the prefix.
    pub(super) fn sort_with_limit(
        &mut self,
        columns: &[OrderBy],
        decoder: &Decoder,
        keep_first: Option<usize>,
    ) {
        if columns.is_empty() || self.buffer.len() <= 1 {
            if let Some(k) = keep_first {
                self.buffer.truncate(k);
            }
            return;
        }

        if let Some(0) = keep_first {
            self.buffer.clear();
            return;
        }

        // Calculate column indices once, since fetching indices by name is O(number of columns).
        let mut cols: smallvec::SmallVec<[OrderBy; 2]> = smallvec::SmallVec::new();
        for column in columns {
            match column {
                OrderBy::Asc(..) | OrderBy::Desc(..) | OrderBy::AscVectorL2(_, _) => {
                    cols.push(column.clone())
                }
                OrderBy::AscColumn(name, nulls) => {
                    if let Some(index) = decoder.row_description().field_index(name) {
                        cols.push(OrderBy::Asc(index + 1, *nulls));
                    }
                }
                OrderBy::DescColumn(name, nulls) => {
                    if let Some(index) = decoder.row_description().field_index(name) {
                        cols.push(OrderBy::Desc(index + 1, *nulls));
                    }
                }
                OrderBy::AscVectorL2Column(name, vector) => {
                    if let Some(index) = decoder.row_description().field_index(name) {
                        cols.push(OrderBy::AscVectorL2(index + 1, vector.clone()));
                    }
                }
            }
        }

        if cols.is_empty() {
            if let Some(k) = keep_first {
                self.buffer.truncate(k);
            }
            return;
        }

        enum SortKey {
            Datum(Option<Datum>),
            VectorDist(Option<f32>),
        }

        #[inline]
        fn extract_key(row: &DataRow, col: &OrderBy, decoder: &Decoder) -> SortKey {
            let Some(index) = col.index() else {
                return SortKey::Datum(None);
            };
            match row.get_column(index, decoder) {
                Ok(Some(val)) => {
                    if let OrderBy::AscVectorL2(_, vector) = col {
                        let dist = TryInto::<Vector>::try_into(val.value)
                            .ok()
                            .map(|v| v.distance_l2_squared(vector));
                        SortKey::VectorDist(dist)
                    } else {
                        SortKey::Datum(Some(val.value))
                    }
                }
                _ => match col {
                    OrderBy::AscVectorL2(_, _) => SortKey::VectorDist(None),
                    _ => SortKey::Datum(None),
                },
            }
        }

        #[inline]
        fn cmp_key(left: &SortKey, right: &SortKey, col: &OrderBy) -> Ordering {
            match (left, right) {
                (SortKey::VectorDist(Some(a)), SortKey::VectorDist(Some(b))) => {
                    a.partial_cmp(b).unwrap_or(Ordering::Equal)
                }
                (SortKey::Datum(Some(a)), SortKey::Datum(Some(b))) => {
                    let null_ord = if col.nulls_first() {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    };
                    match (a, b) {
                        (Datum::Null, Datum::Null) => Ordering::Equal,
                        (Datum::Null, _) => null_ord,
                        (_, Datum::Null) => null_ord.reverse(),
                        (a, b) if col.asc() => a.partial_cmp(b).unwrap_or(Ordering::Equal),
                        (a, b) => b.partial_cmp(a).unwrap_or(Ordering::Equal),
                    }
                }
                _ => Ordering::Equal,
            }
        }

        let n = self.buffer.len();
        let mut slots: Vec<Option<DataRow>> = self.buffer.drain(..).map(Some).collect();

        if cols.len() == 1 {
            let col = &cols[0];
            let mut keyed: Vec<(SortKey, usize)> = slots
                .iter()
                .enumerate()
                .map(|(i, row)| (extract_key(row.as_ref().unwrap(), col, decoder), i))
                .collect();
            let cmp = |(ka, ia): &(SortKey, usize), (kb, ib): &(SortKey, usize)| {
                cmp_key(ka, kb, col).then_with(|| ia.cmp(ib))
            };
            if let Some(k) = keep_first
                && k < n
            {
                keyed.select_nth_unstable_by(k, cmp);
                keyed.truncate(k);
            }
            keyed.sort_by(cmp);
            self.buffer.reserve(keyed.len());
            for (_, idx) in keyed {
                self.buffer.push_back(slots[idx].take().unwrap());
            }
        } else {
            let mut keyed: Vec<(smallvec::SmallVec<[SortKey; 2]>, usize)> = slots
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let r = row.as_ref().unwrap();
                    let keys = cols
                        .iter()
                        .map(|col| extract_key(r, col, decoder))
                        .collect();
                    (keys, i)
                })
                .collect();
            let cmp = |(ka, ia): &(smallvec::SmallVec<[SortKey; 2]>, usize),
                       (kb, ib): &(smallvec::SmallVec<[SortKey; 2]>, usize)| {
                for ((a, b), col) in ka.iter().zip(kb.iter()).zip(cols.iter()) {
                    let ord = cmp_key(a, b, col);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                ia.cmp(ib)
            };
            if let Some(k) = keep_first
                && k < n
            {
                keyed.select_nth_unstable_by(k, cmp);
                keyed.truncate(k);
            }
            keyed.sort_by(cmp);
            self.buffer.reserve(keyed.len());
            for (_, idx) in keyed {
                self.buffer.push_back(slots[idx].take().unwrap());
            }
        }
    }

    /// Execute aggregate functions.
    ///
    /// This function is the entrypoint for aggregation, so if you're reading this,
    /// understand that this will be a WIP for a while. Some (many) assumptions are made
    /// about queries and they will be tested (and adjusted) over time.
    ///
    /// Some aggregates will require query rewriting. This information will need to be passed in,
    /// and extra columns fetched from Postgres removed from the final result.
    pub(super) fn aggregate(
        &mut self,
        aggregate: &Aggregate,
        decoder: &Decoder,
        plan: Option<&ProjectionRewritePlan>,
    ) -> Result<(), super::Error> {
        let buffer: VecDeque<DataRow> = std::mem::take(&mut self.buffer);
        let rows = if aggregate.is_empty() {
            buffer
        } else if let Some(aggregates) = Aggregates::new(&buffer, decoder, aggregate, plan) {
            aggregates.aggregate()?
        } else {
            buffer
        };

        self.buffer = rows;

        Ok(())
    }

    /// Collect the merged `HAVING` operands, before hidden columns are dropped.
    pub(super) fn having_inputs(
        &self,
        plan: Option<&ProjectionRewritePlan>,
        decoder: &Decoder,
    ) -> Result<Option<HavingInputs>, super::Error> {
        let Some(having) = plan.and_then(|plan| plan.having.as_deref()) else {
            return Ok(None);
        };
        Ok(Some(HavingInputs::new(
            &self.buffer,
            having.rewrite().operand_aliases(),
            decoder,
        )?))
    }

    pub(super) fn drop_helper_columns(
        &mut self,
        plan: Option<&ProjectionRewritePlan>,
        decoder: &Decoder,
    ) {
        let Some(plan) = plan else {
            return;
        };

        let drop = plan.drop_columns(decoder.row_description());

        for row in self.buffer.iter_mut() {
            row.drop_columns(&drop);
        }
    }

    /// Remove duplicate rows of a plain `DISTINCT`. Runs on the rows the
    /// client gets, after the helper columns are dropped.
    pub(super) fn distinct(&mut self) {
        self.buffer.retain(|row| self.distinct.insert(row.clone()));
    }

    /// Keep the first row of every `DISTINCT ON` key. Runs on sorted rows
    /// that still have their helper columns, which can hold the key.
    pub(super) fn distinct_on(&mut self, columns: &[DistinctColumn], decoder: &Decoder) {
        // Resolved once: looking a name up is O(number of columns).
        let Some(indices) = columns
            .iter()
            .map(|column| match column {
                DistinctColumn::Index(index) => Some(*index),
                DistinctColumn::Name(name) | DistinctColumn::Hidden(name) => {
                    decoder.row_description().field_index(name)
                }
            })
            .collect::<Option<Vec<_>>>()
        else {
            // Without the whole key every row would look like a duplicate.
            return;
        };

        self.buffer.retain(|row| {
            let mut key = DataRow::new();
            for index in &indices {
                if let Some(data) = row.column(*index) {
                    key.add(data);
                }
            }

            self.distinct.insert(key)
        });
    }

    /// Take messages from buffer.
    pub(super) fn take(&mut self) -> Option<Message> {
        if self.full {
            self.buffer.pop_front().map(|s| s.message())
        } else {
            None
        }
    }

    /// The buffer holds rows the client can read now.
    pub(super) fn can_take(&self) -> bool {
        self.full && !self.is_empty()
    }

    /// Execute LIMIT ... OFFSET ...
    pub(super) fn limit(&mut self, limit: &Limit) {
        let offset = limit.offset.unwrap_or(0);
        self.buffer.drain(..offset.min(self.buffer.len()));

        if let Some(limit) = limit.limit {
            self.buffer.truncate(limit);
        }
    }

    pub(super) fn len(&self) -> usize {
        self.buffer.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear the buffer.
    ///
    /// Use this in case of an aggregation/sort/post-processing error. The data in the buffer
    /// is not valid for client consumption.
    pub(super) fn clear(&mut self) {
        self.buffer.clear();
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::frontend::router::parser::Nulls;
    use crate::net::{Datum, Field, Format, RowDescription};
    use bytes::Bytes;

    #[test]
    fn test_sort_buffer() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::bigint("one"), Field::text("two")]);
        let columns = [
            OrderBy::Asc(1, Nulls::Default),
            OrderBy::Desc(2, Nulls::Default),
        ];

        for i in 0..25_i64 {
            let mut dr = DataRow::new();
            dr.add(25 - i).add((25 - i).to_string());
            buf.add(dr.message()).unwrap();
        }

        let decoder = Decoder::from(rd);

        buf.sort(&columns, &decoder);
        buf.mark_full();

        let mut i = 1;
        while let Some(message) = buf.take() {
            let dr = DataRow::from_bytes(message.to_bytes()).unwrap();
            let one = dr.get::<i64>(0, Format::Text).unwrap();
            let two = dr.get::<String>(1, Format::Text).unwrap();
            assert_eq!(one, i);
            assert_eq!(two, i.to_string());
            i += 1;
        }

        assert_eq!(i, 26);
    }

    fn sorted_with_nulls(order_by: OrderBy) -> Vec<Option<i64>> {
        let mut buf = Buffer::default();
        let decoder = Decoder::from(RowDescription::new(&[Field::bigint("value")]));

        for value in [Some(2_i64), None, Some(1), None, Some(3)] {
            let mut dr = DataRow::new();
            dr.add(value);
            buf.add(dr.message()).unwrap();
        }

        buf.sort(&[order_by], &decoder);
        buf.mark_full();

        let mut sorted = vec![];
        while let Some(message) = buf.take() {
            let dr = DataRow::from_bytes(message.to_bytes()).unwrap();
            sorted.push(dr.get::<i64>(0, Format::Text));
        }
        sorted
    }

    #[test]
    fn test_sort_buffer_nulls_default() {
        assert_eq!(
            sorted_with_nulls(OrderBy::Asc(1, Nulls::Default)),
            [Some(1), Some(2), Some(3), None, None]
        );
        assert_eq!(
            sorted_with_nulls(OrderBy::Desc(1, Nulls::Default)),
            [None, None, Some(3), Some(2), Some(1)]
        );
    }

    #[test]
    fn test_sort_buffer_nulls_first_last() {
        assert_eq!(
            sorted_with_nulls(OrderBy::Asc(1, Nulls::First)),
            [None, None, Some(1), Some(2), Some(3)]
        );
        assert_eq!(
            sorted_with_nulls(OrderBy::Asc(1, Nulls::Last)),
            [Some(1), Some(2), Some(3), None, None]
        );
        assert_eq!(
            sorted_with_nulls(OrderBy::Desc(1, Nulls::First)),
            [None, None, Some(3), Some(2), Some(1)]
        );
        assert_eq!(
            sorted_with_nulls(OrderBy::Desc(1, Nulls::Last)),
            [Some(3), Some(2), Some(1), None, None]
        );
    }

    #[test]
    fn test_sort_buffer_nulls_by_column_name() {
        assert_eq!(
            sorted_with_nulls(OrderBy::AscColumn("value".into(), Nulls::First)),
            [None, None, Some(1), Some(2), Some(3)]
        );
        assert_eq!(
            sorted_with_nulls(OrderBy::DescColumn("value".into(), Nulls::Last)),
            [Some(3), Some(2), Some(1), None, None]
        );
    }

    #[test]
    fn test_aggregate_buffer() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::bigint("count")]);
        let agg = Aggregate::new_count(0);

        for _ in 0..6 {
            let mut dr = DataRow::new();
            dr.add(15_i64);
            buf.add(dr.message()).unwrap();
        }

        buf.aggregate(&agg, &Decoder::from(rd), None).unwrap();
        buf.mark_full();

        assert_eq!(buf.len(), 1);
        let row = buf.take().unwrap();
        let dr = DataRow::from_bytes(row.to_bytes()).unwrap();
        let count = dr.get::<i64>(0, Format::Text).unwrap();
        assert_eq!(count, 15 * 6);
    }

    #[test]
    fn test_aggregate_buffer_group_by() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::bigint("count"), Field::text("email")]);
        let agg = Aggregate::new_count_group_by(0, &[1]);
        let emails = ["test@test.com", "admin@test.com"];

        for email in emails {
            for _ in 0..6 {
                let mut dr = DataRow::new();
                dr.add(15_i64);
                dr.add(email);
                buf.add(dr.message()).unwrap();
            }
        }

        buf.aggregate(&agg, &Decoder::from(rd), None).unwrap();
        buf.mark_full();

        assert_eq!(buf.len(), 2);
        for _ in &emails {
            let row = buf.take().unwrap();
            let dr = DataRow::from_bytes(row.to_bytes()).unwrap();
            let count = dr.get::<i64>(0, Format::Text).unwrap();
            assert_eq!(count, 15 * 6);
        }
    }

    #[test]
    fn test_sort_buffer_with_timestamps() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::timestamp("created_at"), Field::text("name")]);
        let columns = [OrderBy::Asc(1, Nulls::Default)]; // Sort by timestamp column

        // Add timestamps in random order
        let timestamps = [
            "2025-01-15 10:30:45.123456",
            "2025-01-14 09:15:30.000000",
            "2025-01-16 14:45:00.987654",
            "2025-01-13 08:00:00.000000",
            "2025-01-15 10:30:45.123455", // 1 microsecond before first
        ];

        for (i, ts) in timestamps.iter().enumerate() {
            let mut dr = DataRow::new();
            dr.add(ts.to_string()).add(format!("item_{}", i));
            buf.add(dr.message()).unwrap();
        }

        let decoder = Decoder::from(rd);

        buf.sort(&columns, &decoder);
        buf.mark_full();

        // Verify timestamps are sorted
        let expected_order = [
            "2025-01-13 08:00:00.000000",
            "2025-01-14 09:15:30.000000",
            "2025-01-15 10:30:45.123455",
            "2025-01-15 10:30:45.123456",
            "2025-01-16 14:45:00.987654",
        ];

        for expected in expected_order {
            let message = buf.take().expect("Should have message");
            let dr = DataRow::from_bytes(message.to_bytes()).unwrap();
            let ts = dr.get::<String>(0, Format::Text).unwrap();
            assert_eq!(ts, expected);
        }
    }

    #[test]
    fn test_sort_buffer_with_numeric() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::numeric("price"), Field::text("product")]);
        let columns = [OrderBy::Desc(1, Nulls::Default)]; // Sort by numeric column descending

        // Add numeric values in random order
        let prices = [
            "199.99", "50.25", "1000.00", "75.50", "199.98", // Very close to first value
            "0.99", "1000.01", // Slightly more than 1000
        ];

        for (i, price) in prices.iter().enumerate() {
            let mut dr = DataRow::new();
            dr.add(price.to_string()).add(format!("product_{}", i));
            buf.add(dr.message()).unwrap();
        }

        let decoder = Decoder::from(rd);

        buf.sort(&columns, &decoder);
        buf.mark_full();

        // Verify numeric values are sorted in descending order
        let expected_order = [
            "1000.01", "1000.00", "199.99", "199.98", "75.50", "50.25", "0.99",
        ];

        for expected in expected_order {
            let message = buf.take().expect("Should have message");
            let dr = DataRow::from_bytes(message.to_bytes()).unwrap();
            let price = dr.get::<String>(0, Format::Text).unwrap();
            assert_eq!(price, expected);
        }
    }

    // Helper function to create PostgreSQL binary NUMERIC data
    fn create_binary_numeric(value: &str) -> Vec<u8> {
        use crate::net::messages::bind::Format;
        use crate::net::messages::data_types::FromDataType;
        use pgdog_postgres_types::Numeric;
        use rust_decimal::Decimal;
        use std::str::FromStr;

        // Use our actual Numeric implementation
        let decimal = Decimal::from_str(value).unwrap();
        let numeric = Numeric::from(decimal);
        numeric.encode(Format::Binary).unwrap().to_vec()
    }

    #[test]
    fn test_sort_buffer_with_numeric_binary() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::numeric_binary("price"), Field::text("product")]);
        let columns = [OrderBy::Desc(1, Nulls::Default)]; // Sort by numeric column descending

        // Test values with their expected binary representations
        let test_cases = [
            ("199.99", "199.99"),
            ("50.25", "50.25"),
            ("1000.00", "1000.00"),
            ("75.50", "75.50"),
            ("199.98", "199.98"),
            ("0.99", "0.99"),
            ("1000.01", "1000.01"),
        ];

        for (i, (price, _)) in test_cases.iter().enumerate() {
            let mut dr = DataRow::new();
            let binary_data = create_binary_numeric(price);
            dr.add(Bytes::from(binary_data))
                .add(format!("product_{}", i));
            buf.add(dr.message()).unwrap();
        }

        let decoder = Decoder::from(rd);
        buf.sort(&columns, &decoder);
        buf.mark_full();

        let expected_order = [
            "1000.01", "1000.00", "199.99", "199.98", "75.50", "50.25", "0.99",
        ];

        for expected in expected_order {
            let message = buf.take().expect("Should have message");
            let dr = DataRow::from_bytes(message.to_bytes()).unwrap();
            // Get the numeric value and convert to string for comparison
            let column = dr.get_column(0, &decoder).unwrap().unwrap();
            if let Datum::Numeric(numeric) = column.value {
                assert_eq!(numeric.to_string(), expected);
            } else {
                panic!("Expected Numeric datum, got {:?}", column.value);
            }
        }
    }

    #[test]
    fn test_sort_buffer_with_numeric_edge_cases() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::numeric("value"), Field::text("description")]);
        let columns = [OrderBy::Asc(1, Nulls::Default)]; // Sort by numeric column ascending

        // Test edge cases: negative numbers, very large numbers, very small decimals, zero
        let values = [
            "-999.99",
            "0",
            "0.001",
            "999999999999.99",
            "-0.001",
            "123.4500000",
            "123.45",
        ];

        for (i, value) in values.iter().enumerate() {
            let mut dr = DataRow::new();
            dr.add(value.to_string()).add(format!("case_{}", i));
            buf.add(dr.message()).unwrap();
        }

        let decoder = Decoder::from(rd);
        buf.sort(&columns, &decoder);
        buf.mark_full();

        // Expected order: ascending numeric sort
        // Note: equal values maintain input order (stable sort)
        let expected_order = [
            "-999.99",
            "-0.001",
            "0",
            "0.001",
            "123.4500000",
            "123.45",
            "999999999999.99",
        ];

        for expected in expected_order {
            let message = buf.take().expect("Should have message");
            let dr = DataRow::from_bytes(message.to_bytes()).unwrap();
            let value = dr.get::<String>(0, Format::Text).unwrap();
            assert_eq!(value, expected);
        }
    }

    #[test]
    fn test_limit() {
        let mut buf = Buffer::default();

        for i in 0..10_i64 {
            let mut dr = DataRow::new();
            dr.add(i);
            buf.add(dr.message()).unwrap();
        }

        // LIMIT 5
        let mut b = buf.clone();
        b.limit(&Limit {
            limit: Some(5),
            offset: None,
        });
        assert_eq!(b.len(), 5);

        // OFFSET 3
        let mut b = buf.clone();
        b.limit(&Limit {
            limit: None,
            offset: Some(3),
        });
        assert_eq!(b.len(), 7);

        // LIMIT 4 OFFSET 2
        let mut b = buf.clone();
        b.limit(&Limit {
            limit: Some(4),
            offset: Some(2),
        });
        b.mark_full();
        assert_eq!(b.len(), 4);
        for expected in 2..6_i64 {
            let dr = DataRow::from_bytes(b.take().unwrap().to_bytes()).unwrap();
            assert_eq!(dr.get::<i64>(0, Format::Text).unwrap(), expected);
        }

        // No limit/offset
        let mut b = buf.clone();
        b.limit(&Limit {
            limit: None,
            offset: None,
        });
        assert_eq!(b.len(), 10);

        // Offset > len
        let mut b = buf.clone();
        b.limit(&Limit {
            limit: None,
            offset: Some(100),
        });
        assert_eq!(b.len(), 0);

        // LIMIT 0
        let mut b = buf.clone();
        b.limit(&Limit {
            limit: Some(0),
            offset: None,
        });
        assert_eq!(b.len(), 0);
    }

    #[test]
    fn test_distinct() {
        let mut buf = Buffer::default();
        let rd = RowDescription::new(&[Field::bigint("id"), Field::text("email")]);
        let decoder = Decoder::from(rd);

        for email in ["test@test.com", "apples@test.com", "domain@test.com"] {
            for i in 0..5 {
                let mut dr = DataRow::new();
                dr.add(i as i64);
                dr.add(email);
                buf.add(dr.message()).unwrap();
            }
        }

        let mut distinct_row = buf.clone();
        distinct_row.distinct();

        assert_eq!(distinct_row.buffer.len(), 15);

        for distinct in [
            DistinctColumn::Index(0),
            DistinctColumn::Name("id".to_string()),
        ] {
            let mut distinct_id = buf.clone();
            distinct_id.distinct_on(&[distinct], &decoder);
            assert_eq!(distinct_id.buffer.len(), 5);
        }

        for distinct in [
            DistinctColumn::Index(1),
            DistinctColumn::Name("email".to_string()),
        ] {
            let mut distinct_id = buf.clone();
            distinct_id.distinct_on(&[distinct], &decoder);
            assert_eq!(distinct_id.buffer.len(), 3);
        }

        // A key that isn't in the rows can't tell them apart: all are kept.
        let mut missing = buf.clone();
        missing.distinct_on(&[DistinctColumn::Name("missing".into())], &decoder);
        assert_eq!(missing.buffer.len(), 15);

        let mut buf = Buffer::default();

        for email in ["test@test.com", "apples@test.com", "domain@test.com"] {
            for _ in 0..5 {
                let mut dr = DataRow::new();
                dr.add(5_i64);
                dr.add(email);
                buf.add(dr.message()).unwrap();
            }
        }

        assert_eq!(buf.buffer.len(), 15);
        buf.distinct();

        assert_eq!(buf.buffer.len(), 3);
    }

    #[test]
    #[ignore]
    fn bench_buffer_sort_and_limit() {
        use std::time::Instant;

        const ROWS: usize = 20_000;
        let rd = RowDescription::new(&[
            Field::bigint("id"),
            Field::double("score"),
            Field::text("tenant"),
            Field::bigint("ts"),
        ]);
        let decoder = Decoder::from(rd);

        let mut base = Buffer::default();
        for i in 0..ROWS {
            let id = ((i.wrapping_mul(2654435761)) % ROWS) as i64;
            let score = ((i.wrapping_mul(1103515245).wrapping_add(12345)) % 100_000) as f64 / 100.0;
            let mut dr = DataRow::new();
            dr.add(id)
                .add(score)
                .add(format!("tenant-{:04}", i % 250))
                .add(1_765_000_000_i64 + (i as i64));
            base.add(dr.message()).unwrap();
        }

        let order_cols = [
            OrderBy::Desc(2, Nulls::Default),
            OrderBy::Asc(1, Nulls::Default),
        ];
        let limit_cfg = Limit {
            limit: Some(100),
            offset: Some(0),
        };

        let mut best_sort_ms = f64::MAX;
        let mut first_id = 0_i64;
        for _ in 0..5 {
            let mut buf = base.clone();
            let t = Instant::now();
            buf.sort(&order_cols, &decoder);
            buf.limit(&limit_cfg);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            buf.mark_full();
            let first = DataRow::from_bytes(buf.take().unwrap().to_bytes()).unwrap();
            first_id = first.get::<i64>(0, Format::Text).unwrap();
            if ms < best_sort_ms {
                best_sort_ms = ms;
            }
        }

        let mut best_partial_ms = f64::MAX;
        let mut partial_id = 0_i64;
        for _ in 0..5 {
            let mut buf = base.clone();
            let t = Instant::now();
            buf.sort_with_limit(&order_cols, &decoder, Some(100));
            buf.limit(&limit_cfg);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            buf.mark_full();
            let first = DataRow::from_bytes(buf.take().unwrap().to_bytes()).unwrap();
            partial_id = first.get::<i64>(0, Format::Text).unwrap();
            if ms < best_partial_ms {
                best_partial_ms = ms;
            }
        }
        assert_eq!(first_id, partial_id);

        eprintln!(
            "BENCH pgdog::Buffer::sort (20k rows text double/bigint): best={:.2}ms (top_id={})",
            best_sort_ms, first_id
        );
        eprintln!(
            "BENCH pgdog::Buffer::sort_with_limit (20k rows text double/bigint, LIMIT 100): best={:.2}ms (top_id={})",
            best_partial_ms, partial_id
        );
    }
}
