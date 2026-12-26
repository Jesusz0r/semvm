//! Direct C-ABI bindings to macOS system `libsqlite3` (ZERO external Rust crates, ZERO Python!).
//! Enables live SQLite introspection (`PRAGMA table_info`) -> `semvm_core::sql_vm::SqlSchema`
//! and real SQL execution & verification directly inside `semvm-native`.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};

use std::sync::Arc;

use semvm_core::sql_vm::SqlSchema;

#[repr(C)]
struct Sqlite3 {
    _private: [u8; 0],
}
#[repr(C)]
struct Sqlite3Stmt {
    _private: [u8; 0],
}

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_NULL: c_int = 5;

extern "C" {
    fn sqlite3_libversion() -> *const c_char;
    fn sqlite3_open(filename: *const c_char, pp_db: *mut *mut Sqlite3) -> c_int;
    fn sqlite3_close(db: *mut Sqlite3) -> c_int;
    fn sqlite3_errmsg(db: *mut Sqlite3) -> *const c_char;
    fn sqlite3_exec(
        db: *mut Sqlite3,
        sql: *const c_char,
        cb: *const c_void,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_prepare_v2(
        db: *mut Sqlite3,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut Sqlite3Stmt,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_finalize(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_column_count(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_column_type(stmt: *mut Sqlite3Stmt, i_col: c_int) -> c_int;
    fn sqlite3_column_text(stmt: *mut Sqlite3Stmt, i_col: c_int) -> *const u8;
}

pub fn sqlite_version() -> String {
    unsafe { CStr::from_ptr(sqlite3_libversion()) }
        .to_string_lossy()
        .into_owned()
}

pub struct SqliteDb {
    db: *mut Sqlite3,
}

impl SqliteDb {
    pub fn open(path: &str) -> Result<Self, String> {
        let cpath = CString::new(path).map_err(|_| "invalid sqlite path")?;
        let mut db: *mut Sqlite3 = std::ptr::null_mut();
        let rc = unsafe { sqlite3_open(cpath.as_ptr(), &mut db) };
        if rc != SQLITE_OK || db.is_null() {
            let msg = if !db.is_null() {
                let s = unsafe { CStr::from_ptr(sqlite3_errmsg(db)) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { sqlite3_close(db) };
                s
            } else {
                format!("sqlite3_open rc={}", rc)
            };
            return Err(msg);
        }
        Ok(Self { db })
    }

    pub fn open_memory() -> Result<Self, String> {
        Self::open(":memory:")
    }

    pub fn exec(&self, sql: &str) -> Result<(), String> {
        let csql = CString::new(sql).map_err(|_| "null byte in SQL")?;
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            sqlite3_exec(
                self.db,
                csql.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut err,
            )
        };
        if rc != SQLITE_OK {
            let msg = if !err.is_null() {
                let s = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
                unsafe { sqlite3_free(err as *mut c_void) };
                s
            } else {
                unsafe { CStr::from_ptr(sqlite3_errmsg(self.db)) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(msg);
        }
        Ok(())
    }

    pub fn query_rows(&self, sql: &str) -> Result<Vec<Vec<String>>, String> {
        let csql = CString::new(sql).map_err(|_| "null byte in SQL")?;
        let mut stmt: *mut Sqlite3Stmt = std::ptr::null_mut();
        let rc = unsafe {
            sqlite3_prepare_v2(
                self.db,
                csql.as_ptr(),
                -1,
                &mut stmt,
                std::ptr::null_mut(),
            )
        };
        if rc != SQLITE_OK || stmt.is_null() {
            let msg = unsafe { CStr::from_ptr(sqlite3_errmsg(self.db)) }
                .to_string_lossy()
                .into_owned();
            return Err(msg);
        }

        let ncols = unsafe { sqlite3_column_count(stmt) };
        let mut rows = Vec::new();
        loop {
            let step = unsafe { sqlite3_step(stmt) };
            if step == SQLITE_ROW {
                let mut row = Vec::with_capacity(ncols as usize);
                for c in 0..ncols {
                    let ct = unsafe { sqlite3_column_type(stmt, c) };
                    if ct == SQLITE_NULL {
                        row.push("NULL".to_string());
                    } else {
                        let ptr = unsafe { sqlite3_column_text(stmt, c) };
                        let s = if ptr.is_null() {
                            String::new()
                        } else {
                            unsafe { CStr::from_ptr(ptr as *const c_char) }
                                .to_string_lossy()
                                .into_owned()
                        };
                        row.push(s);
                    }
                }
                rows.push(row);
            } else if step == SQLITE_DONE {
                break;
            } else {
                let msg = unsafe { CStr::from_ptr(sqlite3_errmsg(self.db)) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { sqlite3_finalize(stmt) };
                return Err(msg);
            }
        }
        unsafe { sqlite3_finalize(stmt) };
        Ok(rows)
    }

    /// Introspect live SQLite tables & column types into `semvm_core::sql_vm::SqlSchema`!
    pub fn introspect_schema(&self) -> Result<(String, Arc<SqlSchema>), String> {
        let tables = self.query_rows(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
        )?;
        let mut spec = String::new();
        for trow in tables {
            let tname = &trow[0];
            let cols = self.query_rows(&format!("PRAGMA table_info({});", tname))?;
            spec.push_str("TABLE ");
            spec.push_str(tname);
            for crow in cols {
                let cname = &crow[1];
                let ctype_raw = crow[2].to_ascii_uppercase();
                let ctype = if ctype_raw.contains("INT") {
                    "INT"
                } else if ctype_raw.contains("REAL")
                    || ctype_raw.contains("FLOA")
                    || ctype_raw.contains("DOUB")
                    || ctype_raw.contains("NUM")
                {
                    "REAL"
                } else {
                    "TEXT"
                };
                spec.push_str(&format!(" {}:{}", cname, ctype));
            }
            spec.push('\n');
        }
        let schema = SqlSchema::parse(&spec)?;
        Ok((spec, schema))
    }
}

impl Drop for SqliteDb {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe { sqlite3_close(self.db) };
        }
    }
}
