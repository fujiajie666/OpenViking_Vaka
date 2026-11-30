use std::ffi::OsString;

use clap::{ArgAction, Parser, Subcommand, ValueEnum};

use crate::{
    CliContext,
    config::Config,
    error::{Error, Result},
    error_ui, handlers,
    output::OutputFormat,
};

const OPENVIKING_COMPILE_URL: &str = "https://api.vikingdb.cn-beijing.volces.com/openviking";
const OPENVIKING_API_KEY_ENV: &str = "OPENVIKING_API_KEY";

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputArg {
    Table,
    Json,
}

impl From<OutputArg> for OutputFormat {
    fn from(value: OutputArg) -> Self {
        match value {
            OutputArg::Table => Self::Table,
            OutputArg::Json => Self::Json,
        }
    }
}

/// OpenViking content and compilation CLI for cloud agents.
#[derive(Parser)]
#[command(name = "ov")]
#[command(about = "OpenViking content and compilation CLI for cloud agents")]
#[command(version = env!("OPENVIKING_CLI_VERSION"))]
#[command(arg_required_else_help = true, disable_help_subcommand = true)]
struct CompileCli {
    /// Choose human-readable table output or machine-readable JSON.
    #[arg(short, long, value_enum, global = true, default_value = "table")]
    output: OutputArg,

    /// Use compact output rendering.
    #[arg(
        long,
        global = true,
        default_value = "true",
        default_missing_value = "true",
        hide = true,
        num_args = 0..=1,
        require_equals = true,
        action = ArgAction::Set,
        value_name = "bool"
    )]
    compact: bool,

    #[command(subcommand)]
    command: CompileCommand,
}

/// Commands available to cloud agents for retrieving, managing, and compiling content.
#[derive(Subcommand)]
enum CompileCommand {
    /// Read file content (Level 2)
    Read {
        /// Viking URI
        #[arg(value_name = "uri")]
        uri: String,
        /// Starting line offset (0-indexed)
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(i64).range(0..), help_heading = "Common options")]
        offset: i64,
        /// Number of lines to read; -1 reads to the end
        #[arg(long, default_value_t = -1, allow_negative_numbers = true, value_parser = clap::value_parser!(i64).range(-1..), help_heading = "Common options")]
        limit: i64,
    },
    /// Replace, append, or create text content
    Write {
        /// Viking URI
        #[arg(value_name = "uri")]
        uri: String,
        /// Content to write
        #[arg(
            long,
            conflicts_with = "from_file",
            value_name = "text",
            help_heading = "Common options"
        )]
        content: Option<String>,
        /// Read content from a local file
        #[arg(
            long = "from-file",
            conflicts_with = "content",
            value_name = "path",
            help_heading = "Common options"
        )]
        from_file: Option<String>,
        /// Append instead of replacing the file
        #[arg(long, help_heading = "Common options")]
        append: bool,
        /// Write mode: replace, append, or create (default: replace)
        #[arg(
            long,
            value_name = "replace|append|create",
            conflicts_with = "append",
            help_heading = "Advanced options"
        )]
        mode: Option<String>,
        /// Wait for async processing to finish
        #[arg(long, default_value = "false", help_heading = "Common options")]
        wait: bool,
        /// Content post-write processing mode
        #[arg(
            long = "processing-mode",
            default_value = "semantic_and_vectors",
            value_parser = ["semantic_and_vectors", "vectors_only"],
            help_heading = "Advanced options"
        )]
        processing_mode: String,
        /// Comma-separated k=v retrieval tags to write with the content
        #[arg(long = "tags", value_delimiter = ',')]
        tags: Vec<String>,
        /// Tag update mode; clear does not require --tags
        #[arg(long = "tag-mode", default_value = "replace", value_parser = ["replace", "append", "clear"])]
        tag_mode: String,
        /// ACL JSON, for example {"acl_mode":"restricted","entries":[]}
        #[arg(long, value_parser = |s: &str| serde_json::from_str::<serde_json::Value>(s))]
        acl: Option<serde_json::Value>,
    },
    /// Run content pattern search
    Grep {
        /// Search root URI (repeat to search multiple roots)
        #[arg(
            short,
            long,
            default_value = "viking://",
            value_name = "uri",
            help_heading = "Common options"
        )]
        uri: Vec<String>,
        /// Excluded URI range. Any entry whose URI falls under this URI prefix is skipped
        #[arg(
            short = 'x',
            long = "exclude-uri",
            value_name = "uri",
            help_heading = "Advanced options"
        )]
        exclude_uri: Option<String>,
        /// Search pattern
        #[arg(value_name = "pattern")]
        pattern: String,
        /// Case insensitive
        #[arg(short, long, help_heading = "Common options")]
        ignore_case: bool,
        /// Number of lines to show after each match
        #[arg(
            short = 'a',
            long = "after-context",
            default_value = "0",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        after_context: i32,
        /// Number of lines to show before each match
        #[arg(
            short = 'b',
            long = "before-context",
            default_value = "0",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        before_context: i32,
        /// Maximum number of results
        #[arg(
            short = 'n',
            long = "node-limit",
            alias = "limit",
            default_value = "256",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        node_limit: i32,
        /// Maximum depth level to traverse (default: 10)
        #[arg(
            short = 'L',
            long = "level-limit",
            default_value = "10",
            value_name = "n",
            help_heading = "Advanced options"
        )]
        level_limit: i32,
        /// Comma-separated k=v retrieval tags; all tags must match
        #[arg(
            long = "tags",
            value_delimiter = ',',
            value_name = "k=v",
            help_heading = "Common options"
        )]
        tags: Vec<String>,
        /// Fields to include in output (currently: tags)
        #[arg(
            short = 'f',
            long = "fields",
            value_delimiter = ',',
            value_name = "FIELDS",
            help_heading = "Output options"
        )]
        fields: Option<Vec<String>>,
    },
    /// Run file glob pattern search
    Glob {
        /// Glob pattern
        #[arg(value_name = "pattern")]
        pattern: String,
        /// Search root URI (repeat to search multiple roots)
        #[arg(
            short,
            long,
            default_value = "viking://",
            value_name = "uri",
            help_heading = "Common options"
        )]
        uri: Vec<String>,
        /// Maximum number of results
        #[arg(
            short = 'n',
            long = "node-limit",
            alias = "limit",
            default_value = "256",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        node_limit: i32,
        /// Simple output (one entry per line)
        #[arg(short, long, help_heading = "Common options")]
        simple: bool,
        /// Comma-separated k=v retrieval tags; all tags must match
        #[arg(
            long = "tags",
            value_delimiter = ',',
            value_name = "k=v",
            help_heading = "Common options"
        )]
        tags: Vec<String>,
        /// Comma-separated fields to display (name,uri,path,type,size,mode,mtime,locked,id,tags)
        #[arg(
            short = 'f',
            long = "fields",
            value_delimiter = ',',
            value_name = "FIELDS",
            help_heading = "Output options"
        )]
        fields: Option<Vec<String>>,
    },
    /// List directory contents
    #[command(alias = "list")]
    Ls {
        /// Viking URI to list (default: viking://)
        #[arg(default_value = "viking://", value_name = "uri")]
        uri: String,
        /// Simple path output (just paths, no table)
        #[arg(short, long, help_heading = "Common options")]
        simple: bool,
        /// List all subdirectories recursively
        #[arg(short, long, help_heading = "Common options")]
        recursive: bool,
        /// Abstract content limit (only for agent output)
        #[arg(
            long = "abs-limit",
            short = 'l',
            default_value = "256",
            value_name = "n",
            help_heading = "Advanced options"
        )]
        abs_limit: i32,
        /// Include directory L0 abstracts (defaults to the selected output mode)
        #[arg(
            long = "include-abstract",
            default_missing_value = "true",
            num_args = 0..=1,
            require_equals = true,
            action = ArgAction::Set,
            value_name = "bool",
            help_heading = "Output options"
        )]
        include_abstract: Option<bool>,
        /// Include directory L1 overviews
        #[arg(
            long = "include-overview",
            default_missing_value = "true",
            num_args = 0..=1,
            require_equals = true,
            action = ArgAction::Set,
            value_name = "bool",
            help_heading = "Output options"
        )]
        include_overview: Option<bool>,
        /// Maximum overview content length
        #[arg(
            long = "overview-limit",
            default_value = "4000",
            value_parser = clap::value_parser!(i32).range(1..),
            value_name = "n",
            help_heading = "Advanced options"
        )]
        overview_limit: i32,
        /// Show all hidden files
        #[arg(short, long, help_heading = "Common options")]
        all: bool,
        /// Maximum number of nodes to list
        #[arg(
            long = "node-limit",
            short = 'n',
            default_value = "256",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        node_limit: i32,
        /// Number of visible entries to skip
        #[arg(
            long,
            default_value = "0",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        offset: i32,
        /// Maximum number of visible entries to return
        #[arg(
            long,
            value_parser = clap::value_parser!(i32).range(1..),
            value_name = "n",
            help_heading = "Common options"
        )]
        limit: Option<i32>,
        /// Sort entries by name or modification time
        #[arg(long, value_parser = ["name", "mtime"], value_name = "field", help_heading = "Common options")]
        sort_by: Option<String>,
        /// Sort direction
        #[arg(
            long,
            requires = "sort_by",
            value_parser = ["asc", "desc"],
            value_name = "order",
            help_heading = "Common options"
        )]
        sort_order: Option<String>,
        /// Comma-separated fields to display (name,uri,path,type,size,mode,mtime,locked,id,count,tags,abstract,overview)
        #[arg(
            short = 'f',
            long = "fields",
            value_delimiter = ',',
            value_name = "FIELDS",
            help_heading = "Output options"
        )]
        fields: Option<Vec<String>>,
        /// Comma-separated k=v retrieval tags; all tags must match
        #[arg(
            long = "tags",
            value_delimiter = ',',
            value_name = "k=v",
            help_heading = "Common options"
        )]
        tags: Vec<String>,
    },
    /// Get directory tree
    Tree {
        /// Viking URI to get tree for
        #[arg(value_name = "uri")]
        uri: String,
        /// Maximum returned abstract length
        #[arg(
            long = "abs-limit",
            short = 'l',
            default_value = "128",
            value_name = "n",
            help_heading = "Advanced options"
        )]
        abs_limit: i32,
        /// Include directory L0 abstracts (defaults to the selected output mode)
        #[arg(
            long = "include-abstract",
            default_missing_value = "true",
            num_args = 0..=1,
            require_equals = true,
            action = ArgAction::Set,
            value_name = "bool",
            help_heading = "Output options"
        )]
        include_abstract: Option<bool>,
        /// Include directory L1 overviews
        #[arg(
            long = "include-overview",
            default_missing_value = "true",
            num_args = 0..=1,
            require_equals = true,
            action = ArgAction::Set,
            value_name = "bool",
            help_heading = "Output options"
        )]
        include_overview: Option<bool>,
        /// Maximum overview content length
        #[arg(
            long = "overview-limit",
            default_value = "4000",
            value_parser = clap::value_parser!(i32).range(1..),
            value_name = "n",
            help_heading = "Advanced options"
        )]
        overview_limit: i32,
        /// Show all hidden files
        #[arg(short, long, help_heading = "Common options")]
        all: bool,
        /// Only include directories
        #[arg(long = "directories-only", help_heading = "Common options")]
        directories_only: bool,
        /// Maximum number of nodes to list
        #[arg(
            long = "node-limit",
            short = 'n',
            default_value = "256",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        node_limit: i32,
        /// Number of visible entries to skip
        #[arg(
            long,
            default_value = "0",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        offset: i32,
        /// Maximum number of visible entries to return
        #[arg(
            long,
            value_parser = clap::value_parser!(i32).range(1..),
            value_name = "n",
            help_heading = "Common options"
        )]
        limit: Option<i32>,
        /// Maximum depth level to traverse (default: 3)
        #[arg(
            short = 'L',
            long = "level-limit",
            default_value = "3",
            value_name = "n",
            help_heading = "Common options"
        )]
        level_limit: i32,
        /// Simple path output (just paths, no tree formatting)
        #[arg(short, long, help_heading = "Common options")]
        simple: bool,
        /// Comma-separated fields to display (name,uri,path,type,size,mode,mtime,locked,id,count,tags,abstract,overview)
        #[arg(
            short = 'f',
            long = "fields",
            value_delimiter = ',',
            value_name = "FIELDS",
            help_heading = "Output options"
        )]
        fields: Option<Vec<String>>,
        /// Comma-separated k=v retrieval tags; all tags must match
        #[arg(
            long = "tags",
            value_delimiter = ',',
            value_name = "k=v",
            help_heading = "Common options"
        )]
        tags: Vec<String>,
    },
    /// Run semantic retrieval
    Find {
        /// Search query
        #[arg(value_name = "query")]
        query: Option<String>,
        /// Image query: local path, data URI, HTTP URL, or viking:// URI
        #[arg(
            long = "image",
            value_name = "path|uri",
            help_heading = "Common options"
        )]
        image: Option<String>,
        /// Target URI
        #[arg(
            short,
            long,
            default_value = "",
            value_name = "uri",
            help_heading = "Common options"
        )]
        uri: String,
        /// Maximum final results returned
        #[arg(
            short = 'n',
            long = "node-limit",
            alias = "limit",
            default_value = "10",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        node_limit: i32,
        /// Score threshold
        #[arg(short, long, value_name = "score", help_heading = "Common options")]
        threshold: Option<f64>,
        /// Only include results on or after this time (e.g. 48h, 7d, 2026-03-10, ISO-8601)
        #[arg(long = "after", value_name = "time", help_heading = "Advanced options")]
        after: Option<String>,
        /// Only include results on or before this time (e.g. 24h, 2026-03-15, ISO-8601)
        #[arg(
            long = "before",
            value_name = "time",
            help_heading = "Advanced options"
        )]
        before: Option<String>,
        /// Only include results with specific level(s) (0=abstract, 1=overview, 2=file)
        #[arg(
            short = 'L',
            long = "level",
            value_delimiter = ',',
            value_name = "0,1,2",
            help_heading = "Common options"
        )]
        level: Option<Vec<i32>>,
        /// Only include results with specific context type(s) (memory, resource, skill)
        #[arg(
            long = "context-type",
            value_delimiter = ',',
            value_name = "type",
            help_heading = "Common options"
        )]
        context_type: Option<Vec<String>>,
        /// Only include results matching all of these explicit tags
        #[arg(long = "tags", value_delimiter = ',')]
        tags: Option<Vec<String>>,
        /// Include the full visible content for every matched URI
        #[arg(long, help_heading = "Advanced options")]
        read_content: bool,
        /// Enable event decay with protection duration: 0 (immediate) or Xm/Xh/Xd
        #[arg(
            long,
            alias = "events_time_decay_protection",
            value_parser = crate::cli::parse_event_time_decay_protection,
            help_heading = "Advanced options"
        )]
        events_time_decay_protection: Option<String>,
    },
    /// Run context-aware retrieval
    Search {
        /// Search query
        #[arg(value_name = "query")]
        query: Option<String>,
        /// Image query: local path, data URI, HTTP URL, or viking:// URI
        #[arg(
            long = "image",
            value_name = "path|uri",
            help_heading = "Common options"
        )]
        image: Option<String>,
        /// Retrieval type
        #[arg(
            long,
            default_value = "semantic",
            value_parser = ["semantic", "keywords"],
            help_heading = "Common options"
        )]
        search_type: String,
        /// Return ranked hits (list) or assembled context (context)
        #[arg(
            long,
            default_value = "list",
            value_parser = ["list", "context"],
            value_name = "list|context",
            help_heading = "Common options"
        )]
        mode: String,
        /// Target URI (list mode only)
        #[arg(
            short,
            long,
            default_value = "",
            value_name = "uri",
            help_heading = "Common options"
        )]
        uri: String,
        /// Session ID for context-aware search
        #[arg(long, value_name = "id", help_heading = "Common options")]
        session_id: Option<String>,
        /// Maximum results per search pass. Search may merge multiple passes.
        #[arg(
            short = 'n',
            long = "node-limit",
            alias = "limit",
            default_value = "10",
            value_parser = clap::value_parser!(i32).range(0..),
            value_name = "n",
            help_heading = "Common options"
        )]
        node_limit: i32,
        /// Score threshold
        #[arg(short, long, value_name = "score", help_heading = "Advanced options")]
        threshold: Option<f64>,
        /// Only include results on or after this time (e.g. 48h, 7d, 2026-03-10, ISO-8601)
        #[arg(long = "after", value_name = "time", help_heading = "Advanced options")]
        after: Option<String>,
        /// Only include results on or before this time (e.g. 24h, 2026-03-15, ISO-8601)
        #[arg(
            long = "before",
            value_name = "time",
            help_heading = "Advanced options"
        )]
        before: Option<String>,
        /// Filter levels (0=abstract, 1=overview, 2=file); ignored in context mode
        #[arg(
            short = 'L',
            long = "level",
            value_delimiter = ',',
            value_name = "0,1,2",
            help_heading = "Advanced options"
        )]
        level: Option<Vec<i32>>,
        /// Only include results with specific context type(s) (memory, resource, skill)
        #[arg(
            long = "context-type",
            value_delimiter = ',',
            value_name = "type",
            help_heading = "Advanced options"
        )]
        context_type: Option<Vec<String>>,
        /// Only include results matching all of these explicit tags
        #[arg(long = "tags", value_delimiter = ',')]
        tags: Option<Vec<String>>,
        /// Include the full visible content for every matched URI (list mode only)
        #[arg(long, help_heading = "Advanced options")]
        read_content: bool,
        /// Enable event decay with protection duration: 0 (immediate) or Xm/Xh/Xd
        #[arg(
            long,
            alias = "events_time_decay_protection",
            value_parser = crate::cli::parse_event_time_decay_protection,
            help_heading = "Advanced options"
        )]
        events_time_decay_protection: Option<String>,
        /// JSON args for keyword search: {"bm25_k1":1.2,"bm25_b":0.75,"post_process_input_limit":1000}
        #[arg(long, value_name = "json", help_heading = "Advanced options")]
        args: Option<String>,
    },
    /// Export context as .ovpack
    Export {
        /// Source URI
        #[arg(value_name = "uri")]
        uri: String,
        /// Output .ovpack file path
        #[arg(value_name = "output.ovpack")]
        to: String,
        /// Include dense vector snapshot when compatible metadata is available
        #[arg(long, default_value_t = false, help_heading = "Common options")]
        include_vectors: bool,
    },
    /// Download file to local path (supports binaries/images)
    Get {
        /// Viking URI
        #[arg(value_name = "uri")]
        uri: String,
        /// Local path (must not exist yet)
        #[arg(value_name = "local-path")]
        local_path: String,
    },
    /// Create directory
    Mkdir {
        /// Directory URI to create
        #[arg(value_name = "uri")]
        uri: String,
        /// Initial directory description
        #[arg(long, value_name = "text", help_heading = "Common options")]
        description: Option<String>,
        /// ACL JSON, for example {"acl_mode":"restricted","entries":[]}
        #[arg(long, value_parser = |s: &str| serde_json::from_str::<serde_json::Value>(s))]
        acl: Option<serde_json::Value>,
    },
    /// Get resource metadata
    Stat {
        /// Viking URI to get metadata for
        #[arg(value_name = "uri")]
        uri: String,
    },
    /// Remove resource
    #[command(alias = "del", alias = "delete")]
    Rm {
        /// Viking URI to remove
        #[arg(value_name = "uri")]
        uri: String,
        /// Remove recursively
        #[arg(short, long, help_heading = "Common options")]
        recursive: bool,
        /// Wait until semantic refresh is complete
        #[arg(long, help_heading = "Common options")]
        wait: bool,
    },
    /// Add skills from a local file, directory, repository, or raw content
    AddSkill(crate::cli::SkillAddArgs),
    /// Submit a compilation and return its task ID
    Compile {
        /// Source files or directories; repeat the flag or separate URIs with commas
        #[arg(
            long = "from",
            required = true,
            value_delimiter = ',',
            value_name = "uri"
        )]
        from_uris: Vec<String>,
        /// Directory for compiled output
        #[arg(long, value_name = "uri")]
        to: String,
        /// Skill directory or SKILL.md URI
        #[arg(long, value_name = "uri")]
        skill: String,
        /// Additional instructions for this compilation
        #[arg(long, value_name = "text")]
        instruction: Option<String>,
    },
    /// Check an asynchronous task
    Task {
        #[command(subcommand)]
        action: CompileTaskCommand,
    },
    /// Query file and directory changes between snapshots
    Snapshot {
        #[command(subcommand)]
        cmd: CompileSnapshotCommand,
    },
    /// Quick health check
    Health,
}

/// Task operations exposed for tracking an asynchronous submission.
#[derive(Subcommand)]
enum CompileTaskCommand {
    /// Show status of a specific task
    Status {
        /// Task ID returned by an asynchronous command, including compile
        #[arg(value_name = "task-id")]
        task_id: String,
    },
}

/// Snapshot access is limited to reading file differences and changed source-file paths.
#[derive(Subcommand)]
enum CompileSnapshotCommand {
    /// Compare one file between two snapshots
    Diff {
        /// viking:// URI of the file to compare
        path: String,
        /// Older commit oid, branch, or tag; omit to compare an empty file
        #[arg(long = "from")]
        from_ref: Option<String>,
        /// Newer commit oid, branch, or tag
        #[arg(long = "to")]
        to_ref: String,
    },
    /// List changed source files under directories between two snapshots
    DiffPaths {
        /// Directory URIs (comma-separated)
        #[arg(long, value_delimiter = ',', required = true, num_args = 1..)]
        paths: Vec<String>,
        /// Older commit oid, branch, or tag; omit to compare an empty tree
        #[arg(long = "from")]
        from_ref: Option<String>,
        /// Newer commit oid, branch, or tag
        #[arg(long = "to")]
        to_ref: String,
        /// Number of changed files to skip
        #[arg(long, default_value_t = 0)]
        offset: u32,
        /// Maximum changed files per page (1–1000)
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..=1000))]
        limit: u32,
    },
}

/// Execute the restricted command set with a Bearer key; report failures and exit nonzero.
pub(super) async fn run() {
    let args: Vec<OsString> = std::env::args_os().collect();
    let command_display = error_ui::display_command(&args);
    let cli = match CompileCli::try_parse_from(&args) {
        Ok(cli) => cli,
        Err(error) => error.exit(),
    };

    let output_format = OutputFormat::from(cli.output);
    let profile = match Config::load_required() {
        Ok(config) => Some(config),
        Err(Error::MissingConfig) => None,
        Err(error) => {
            print_compile_error(&command_display, &error, output_format, cli.compact);
            std::process::exit(2);
        }
    };
    let config = match runtime_config(std::env::var(OPENVIKING_API_KEY_ENV).ok(), profile) {
        Ok(config) => config,
        Err(error) => {
            print_compile_error(&command_display, &error, output_format, cli.compact);
            std::process::exit(2);
        }
    };
    let ctx = CliContext::from_config(
        config,
        output_format,
        cli.compact,
        None,
        None,
        None,
        false,
        None,
        None,
        None,
    );

    let result = match cli.command {
        CompileCommand::AddSkill(args) => {
            handlers::handle_add_skill(args, Default::default(), ctx).await
        }
        CompileCommand::Export {
            uri,
            to,
            include_vectors,
        } => handlers::handle_export(uri, to, include_vectors, ctx).await,
        CompileCommand::Get { uri, local_path } => handlers::handle_get(uri, local_path, ctx).await,
        CompileCommand::Mkdir {
            uri,
            description,
            acl,
        } => handlers::handle_mkdir(uri, description, acl, ctx).await,
        CompileCommand::Stat { uri } => handlers::handle_stat(uri, ctx).await,
        CompileCommand::Rm {
            uri,
            recursive,
            wait,
        } => handlers::handle_rm(uri, recursive, wait, ctx).await,
        CompileCommand::Compile {
            from_uris,
            to,
            skill,
            instruction,
        } => {
            crate::commands::compile::run(
                &ctx.get_client(),
                from_uris,
                Some(to),
                skill,
                instruction,
                None,
                None,
                ctx.output_format,
                ctx.compact,
            )
            .await
        }
        CompileCommand::Task {
            action: CompileTaskCommand::Status { task_id },
        } => {
            crate::commands::task::status(
                &ctx.get_client(),
                &task_id,
                ctx.output_format,
                ctx.compact,
            )
            .await
        }
        CompileCommand::Health => handlers::handle_health(ctx).await,
        CompileCommand::Snapshot { cmd } => {
            let cmd = match cmd {
                CompileSnapshotCommand::Diff {
                    path,
                    from_ref,
                    to_ref,
                } => crate::cli::SnapshotCmd::Diff {
                    path,
                    from_ref,
                    to_ref,
                },
                CompileSnapshotCommand::DiffPaths {
                    paths,
                    from_ref,
                    to_ref,
                    offset,
                    limit,
                } => crate::cli::SnapshotCmd::DiffPaths {
                    paths,
                    from_ref,
                    to_ref,
                    offset,
                    limit,
                },
            };
            crate::commands::snapshot::dispatch(
                &ctx.get_client(),
                cmd,
                ctx.output_format,
                ctx.compact,
            )
            .await
        }
        CompileCommand::Read { uri, offset, limit } => {
            handlers::handle_read(uri, offset, limit, ctx).await
        }
        CompileCommand::Write {
            uri,
            content,
            from_file,
            append,
            mode,
            wait,
            processing_mode,
            tags,
            tag_mode,
            acl,
        } => {
            let effective_mode = if let Some(m) = mode {
                m
            } else if append {
                "append".to_string()
            } else {
                "replace".to_string()
            };
            handlers::handle_write(
                uri,
                content,
                from_file,
                effective_mode,
                wait,
                false,
                processing_mode,
                false,
                tags,
                tag_mode,
                acl,
                ctx,
            )
            .await
        }
        CompileCommand::Grep {
            uri,
            exclude_uri,
            pattern,
            ignore_case,
            after_context,
            before_context,
            node_limit,
            level_limit,
            tags,
            fields,
        } => {
            handlers::handle_grep(
                uri,
                exclude_uri,
                pattern,
                ignore_case,
                after_context,
                before_context,
                node_limit,
                level_limit,
                tags,
                fields,
                ctx,
            )
            .await
        }
        CompileCommand::Glob {
            pattern,
            uri,
            node_limit,
            simple,
            fields,
            tags,
        } => handlers::handle_glob(pattern, uri, node_limit, simple, fields, tags, ctx).await,
        CompileCommand::Ls {
            uri,
            simple,
            recursive,
            abs_limit,
            include_abstract,
            include_overview,
            overview_limit,
            all,
            node_limit,
            offset,
            limit,
            sort_by,
            sort_order,
            fields,
            tags,
        } => {
            handlers::handle_ls(
                uri,
                simple,
                recursive,
                abs_limit,
                include_abstract,
                include_overview,
                overview_limit,
                all,
                node_limit,
                offset,
                limit,
                sort_by,
                sort_order,
                fields,
                tags,
                ctx,
            )
            .await
        }
        CompileCommand::Tree {
            uri,
            abs_limit,
            include_abstract,
            include_overview,
            overview_limit,
            all,
            directories_only,
            node_limit,
            offset,
            limit,
            level_limit,
            simple,
            fields,
            tags,
        } => {
            handlers::handle_tree(
                uri,
                abs_limit,
                include_abstract,
                include_overview,
                overview_limit,
                all,
                directories_only,
                node_limit,
                offset,
                limit,
                level_limit,
                simple,
                fields,
                tags,
                ctx,
            )
            .await
        }
        CompileCommand::Find {
            query,
            image,
            uri,
            node_limit,
            threshold,
            after,
            before,
            level,
            context_type,
            tags,
            read_content,
            events_time_decay_protection,
        } => {
            handlers::handle_find(
                query,
                uri,
                image,
                node_limit,
                threshold,
                after,
                before,
                level,
                context_type,
                tags,
                read_content,
                events_time_decay_protection,
                ctx,
            )
            .await
        }
        CompileCommand::Search {
            query,
            image,
            search_type,
            mode,
            uri,
            session_id,
            node_limit,
            threshold,
            after,
            before,
            level,
            context_type,
            tags,
            read_content,
            events_time_decay_protection,
            args,
        } => {
            handlers::handle_search(
                query,
                uri,
                image,
                search_type,
                mode,
                session_id,
                node_limit,
                threshold,
                after,
                before,
                level,
                context_type,
                tags,
                read_content,
                events_time_decay_protection,
                args,
                ctx,
            )
            .await
        }
    };

    if let Err(error) = result {
        print_compile_error(&command_display, &error, output_format, cli.compact);
        std::process::exit(1);
    }
}

fn print_compile_error(command: &str, error: &Error, output_format: OutputFormat, compact: bool) {
    let message = match error {
        Error::Api { message, .. } => message.clone(),
        _ => error.to_string(),
    };

    if matches!(output_format, OutputFormat::Json) {
        let mut error_body = serde_json::json!({
            "code": error.code(),
            "message": message,
        });
        if let Error::Api {
            details: Some(details),
            ..
        } = error
        {
            error_body["details"] = details.clone();
        }
        let body = serde_json::json!({"ok": false, "error": error_body});
        if compact {
            eprintln!("{body}");
        } else {
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&body).unwrap_or_else(|_| body.to_string())
            );
        }
        return;
    }

    eprintln!("{command}\n\nError [{}]: {message}", error.code());
    if matches!(error, Error::Config(message) if message.contains(OPENVIKING_API_KEY_ENV)) {
        eprintln!("\nSet the key with: export {OPENVIKING_API_KEY_ENV}=\"<your-api-key>\"");
    }
}

/// Use the profile's endpoint, HTTP timeout, and headers with the required environment API key.
fn runtime_config(api_key: Option<String>, profile: Option<Config>) -> Result<Config> {
    let api_key = api_key
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            Error::Config(format!(
                "{OPENVIKING_API_KEY_ENV} is required. Export it before running ov."
            ))
        })?;
    let authorization = format!("Bearer {api_key}");
    authorization
        .parse::<reqwest::header::HeaderValue>()
        .map_err(|_| Error::Config(format!("{OPENVIKING_API_KEY_ENV} is not a valid API key")))?;

    let defaults = Config::default();
    let (service_url, extra_headers, timeout) = match profile {
        Some(config) => (Some(config.url), config.extra_headers, config.timeout),
        None => (None, None, defaults.timeout),
    };
    let service_url = service_url
        .map(|value| value.trim().trim_end_matches('/').to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| OPENVIKING_COMPILE_URL.to_string());
    let parsed_url = reqwest::Url::parse(&service_url)
        .map_err(|_| Error::Config("ovcli.conf contains an invalid URL".to_string()))?;
    if !matches!(parsed_url.scheme(), "http" | "https")
        || parsed_url.host_str().is_none()
        || parsed_url.query().is_some()
        || parsed_url.fragment().is_some()
    {
        return Err(Error::Config(
            "ovcli.conf URL must be an HTTP(S) base URL without a query or fragment".to_string(),
        ));
    }

    let mut headers = extra_headers.unwrap_or_default();
    let auth_header = reqwest::header::AUTHORIZATION.as_str();
    headers.retain(|name, _| {
        !name.eq_ignore_ascii_case(auth_header) && !name.eq_ignore_ascii_case("X-API-Key")
    });
    headers.insert(auth_header.to_string(), authorization);

    let config = Config {
        url: service_url,
        timeout,
        api_key: None,
        extra_headers: Some(headers),
        echo_command: false,
        ..defaults
    };
    config.validate_runtime_values()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{Command, CommandFactory};

    /// Captures shared parsing behavior for commands exposed by both CLI distributions.
    #[derive(Debug, PartialEq)]
    struct ArgumentContract {
        id: String,
        short: Option<char>,
        long: Option<String>,
        aliases: Vec<String>,
        value_names: Vec<String>,
        num_args: String,
        value_delimiter: Option<char>,
        default_values: Vec<String>,
        possible_values: Vec<String>,
        action: String,
        required: bool,
    }

    /// Returns the non-global argument contract for one subcommand in declaration order.
    fn argument_contract(command: &Command) -> Vec<ArgumentContract> {
        command
            .get_arguments()
            .filter(|argument| !argument.is_global_set())
            .map(|argument| ArgumentContract {
                id: argument.get_id().to_string(),
                short: argument.get_short(),
                long: argument.get_long().map(str::to_string),
                aliases: argument
                    .get_all_aliases()
                    .unwrap_or_default()
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                value_names: argument
                    .get_value_names()
                    .unwrap_or_default()
                    .iter()
                    .map(ToString::to_string)
                    .collect(),
                num_args: format!("{:?}", argument.get_num_args()),
                value_delimiter: argument.get_value_delimiter(),
                default_values: argument
                    .get_default_values()
                    .iter()
                    .map(|value| value.to_string_lossy().into_owned())
                    .collect(),
                possible_values: argument
                    .get_possible_values()
                    .iter()
                    .map(|value| value.get_name().to_string())
                    .collect(),
                action: format!("{:?}", argument.get_action()),
                required: argument.is_required_set(),
            })
            .collect()
    }

    #[test]
    fn exposes_only_supported_commands() {
        let command = CompileCli::command();
        assert_eq!(command.get_name(), "ov");

        let names = command
            .get_subcommands()
            .map(|command| command.get_name().to_string())
            .collect::<Vec<_>>();

        assert_eq!(
            names,
            [
                "read",
                "write",
                "grep",
                "glob",
                "ls",
                "tree",
                "find",
                "search",
                "export",
                "get",
                "mkdir",
                "stat",
                "rm",
                "add-skill",
                "compile",
                "task",
                "snapshot",
                "health"
            ]
        );
        assert_eq!(
            command
                .find_subcommand("snapshot")
                .unwrap()
                .get_subcommands()
                .map(|command| command.get_name())
                .collect::<Vec<_>>(),
            ["diff", "diff-paths"]
        );
    }

    #[test]
    fn selected_commands_match_the_full_cli_argument_contract() {
        std::thread::Builder::new()
            .name("compile-cli-contract".to_string())
            .stack_size(16 * 1024 * 1024)
            .spawn(assert_selected_commands_match_the_full_cli)
            .expect("contract test thread must start")
            .join()
            .expect("contract test thread must complete");
    }

    /// Compares selected subcommands on a larger stack because the full Clap tree is deeply nested.
    fn assert_selected_commands_match_the_full_cli() {
        let full_cli = crate::cli::Cli::command();
        let compile_cli = CompileCli::command();

        for name in [
            "read",
            "write",
            "grep",
            "glob",
            "ls",
            "tree",
            "find",
            "search",
            "health",
            "export",
            "get",
            "mkdir",
            "stat",
            "rm",
            "add-skill",
        ] {
            let full_command = full_cli
                .get_subcommands()
                .find(|command| command.get_name() == name)
                .expect("selected command must exist in the full CLI");
            let compile_command = compile_cli
                .get_subcommands()
                .find(|command| command.get_name() == name)
                .expect("selected command must exist in the compile CLI");

            let mut expected = argument_contract(full_command);
            if name == "write" {
                expected
                    .retain(|arg| !matches!(arg.id.as_str(), "use_snapshot" | "defer_processing"));
            }
            assert_eq!(
                argument_contract(compile_command),
                expected,
                "argument contract differs for {name}"
            );
            assert_eq!(
                compile_command.get_all_aliases().collect::<Vec<_>>(),
                full_command.get_all_aliases().collect::<Vec<_>>(),
                "aliases differ for {name}"
            );
        }
        for name in ["diff", "diff-paths"] {
            assert_eq!(
                argument_contract(
                    compile_cli
                        .find_subcommand("snapshot")
                        .unwrap()
                        .find_subcommand(name)
                        .unwrap()
                ),
                argument_contract(
                    full_cli
                        .find_subcommand("snapshot")
                        .unwrap()
                        .find_subcommand(name)
                        .unwrap()
                ),
                "argument contract differs for snapshot {name}"
            );
        }
    }

    #[test]
    fn parses_health_with_json_output() {
        let cli = CompileCli::try_parse_from(["ov", "--output", "json", "health"])
            .expect("health command must accept JSON output");
        assert!(matches!(cli.command, CompileCommand::Health));
        assert!(matches!(cli.output, OutputArg::Json));
    }

    #[test]
    fn parses_direct_compile_with_multiple_sources_and_optional_instruction() {
        let args = [
            "ov", "compile", "--from", "a", "--from", "b", "--to", "out", "--skill", "wiki",
        ];
        for instruction in [None, Some("summarize")] {
            let extra = instruction.map(|text| ["--instruction", text]);
            let cli =
                CompileCli::try_parse_from(args.into_iter().chain(extra.into_iter().flatten()))
                    .unwrap();
            assert!(
                matches!(cli.command, CompileCommand::Compile { from_uris, to, skill, instruction: parsed }
                if from_uris == ["a", "b"] && to == "out" && skill == "wiki" && parsed.as_deref() == instruction)
            );
        }
    }

    #[test]
    fn parses_write_options() {
        let cli = CompileCli::try_parse_from([
            "ov",
            "write",
            "viking://resources/a.md",
            "--content",
            "hello",
            "--mode",
            "create",
            "--wait",
            "--processing-mode",
            "vectors_only",
            "--tags",
            "env=prod,team=search",
            "--tag-mode",
            "append",
            "--acl",
            r#"{"acl_mode":"restricted","entries":[]}"#,
        ])
        .expect("write command should parse");

        match cli.command {
            CompileCommand::Write {
                uri,
                content,
                from_file,
                append,
                mode,
                wait,
                processing_mode,
                tags,
                tag_mode,
                acl,
            } => {
                assert_eq!(uri, "viking://resources/a.md");
                assert_eq!(content.as_deref(), Some("hello"));
                assert!(from_file.is_none());
                assert!(!append);
                assert_eq!(mode.as_deref(), Some("create"));
                assert!(wait);
                assert_eq!(processing_mode, "vectors_only");
                assert_eq!(tags, ["env=prod", "team=search"]);
                assert_eq!(tag_mode, "append");
                assert_eq!(
                    acl,
                    Some(serde_json::json!({"acl_mode": "restricted", "entries": []}))
                );
            }
            _ => panic!("expected write command"),
        }
    }

    #[test]
    fn write_defaults_to_semantic_and_vectors_and_accepts_vectors_only() {
        let args = [
            "ov",
            "write",
            "viking://resources/a.md",
            "--content",
            "hello",
        ];
        let cli = CompileCli::try_parse_from(args).unwrap();
        assert!(matches!(
            cli.command,
            CompileCommand::Write { processing_mode, .. }
                if processing_mode == "semantic_and_vectors"
        ));
        for mode in ["semantic_and_vectors", "vectors_only"] {
            let cli =
                CompileCli::try_parse_from(args.into_iter().chain(["--processing-mode", mode]))
                    .expect("supported processing modes must parse");
            assert!(matches!(
                cli.command,
                CompileCommand::Write { processing_mode, .. } if processing_mode == mode
            ));
        }
        let error =
            CompileCli::try_parse_from(args.into_iter().chain(["--processing-mode", "invalid"]))
                .err()
                .expect("unsupported processing modes must be rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
        let mut command = CompileCli::command();
        let write = command.find_subcommand_mut("write").unwrap();
        for help in [
            write.render_help().to_string(),
            write.render_long_help().to_string(),
        ] {
            assert!(help.contains("vectors_only"));
            assert!(help.contains("semantic_and_vectors"));
        }
    }

    #[test]
    fn rejects_other_mutating_and_administration_commands() {
        for args in [
            vec!["help"],
            vec!["task", "list"],
            vec!["task", "cancel", "id"],
            vec!["compile", "create"],
            vec!["compile", "--compile-name", "wiki"],
            vec!["write", "viking://resources/a", "--use-snapshot"],
            vec!["write", "viking://resources/a", "--defer-processing"],
        ] {
            let error = CompileCli::try_parse_from(std::iter::once("ov").chain(args))
                .err()
                .unwrap();
            assert!(matches!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument | clap::error::ErrorKind::InvalidSubcommand
            ));
        }
        assert!(CompileCli::try_parse_from(["ov", "config"]).is_err());
        assert!(CompileCli::try_parse_from(["ov", "mv", "a", "b"]).is_err());
        for command in ["commit", "restore", "ignore-set", "show", "log"] {
            assert!(CompileCli::try_parse_from(["ov", "snapshot", command]).is_err());
        }
        for source in ["manual", "agent", "compile"] {
            assert!(
                CompileCli::try_parse_from([
                    "ov",
                    "write",
                    "viking://resources/a.md",
                    "--content",
                    "hello",
                    "--edit-source",
                    source,
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn parses_snapshot_diff_with_optional_base_and_required_path_and_target() {
        let args = [
            "ov",
            "snapshot",
            "diff",
            "viking://resources/a.md",
            "--to",
            "main",
        ];
        let cli = CompileCli::try_parse_from(args).unwrap();
        assert!(matches!(
            cli.command,
            CompileCommand::Snapshot {
                cmd: CompileSnapshotCommand::Diff { path, from_ref: None, to_ref }
            } if path == "viking://resources/a.md" && to_ref == "main"
        ));
        let cli = CompileCli::try_parse_from(args.into_iter().chain(["--from", "base"])).unwrap();
        assert!(matches!(
            cli.command,
            CompileCommand::Snapshot {
                cmd: CompileSnapshotCommand::Diff { from_ref: Some(from_ref), .. }
            } if from_ref == "base"
        ));
        assert!(CompileCli::try_parse_from(["ov", "snapshot", "diff", "--to", "main"]).is_err());
        assert!(
            CompileCli::try_parse_from(["ov", "snapshot", "diff", "viking://resources/a.md"])
                .is_err()
        );
    }

    #[test]
    fn parses_snapshot_diff_paths_and_validates_pagination() {
        let args = [
            "ov",
            "snapshot",
            "diff-paths",
            "--paths",
            "viking://resources/a,viking://resources/b",
            "--to",
            "main",
        ];
        let cli = CompileCli::try_parse_from(args).unwrap();
        assert!(matches!(
            cli.command,
            CompileCommand::Snapshot {
                cmd: CompileSnapshotCommand::DiffPaths { paths, from_ref: None, to_ref, offset: 0, limit: 100 }
            } if paths == ["viking://resources/a", "viking://resources/b"] && to_ref == "main"
        ));
        let cli = CompileCli::try_parse_from(
            args.into_iter()
                .chain(["--from", "base", "--offset", "20", "--limit", "1000"]),
        )
        .unwrap();
        assert!(matches!(
            cli.command,
            CompileCommand::Snapshot {
                cmd: CompileSnapshotCommand::DiffPaths { from_ref: Some(from_ref), offset: 20, limit: 1000, .. }
            } if from_ref == "base"
        ));
        for limit in ["0", "1001"] {
            assert!(
                CompileCli::try_parse_from(args.into_iter().chain(["--limit", limit])).is_err()
            );
        }
        assert!(
            CompileCli::try_parse_from(["ov", "snapshot", "diff-paths", "--to", "main"]).is_err()
        );
        assert!(
            CompileCli::try_parse_from([
                "ov",
                "snapshot",
                "diff-paths",
                "--paths",
                "viking://resources"
            ])
            .is_err()
        );
    }

    #[test]
    fn runtime_config_uses_configured_service_or_default_and_vault_key() {
        let config = runtime_config(
            Some("  secret  ".to_string()),
            Some(Config {
                url: " https://stg.example.com/openviking/ ".to_string(),
                timeout: 300.0,
                ..Config::default()
            }),
        )
        .expect("valid config");

        assert_eq!(config.url, "https://stg.example.com/openviking");
        assert_eq!(config.timeout, 300.0);
        assert!(config.api_key.is_none());
        assert_eq!(
            config
                .extra_headers
                .as_ref()
                .and_then(|headers| headers.get(reqwest::header::AUTHORIZATION.as_str()))
                .map(String::as_str),
            Some("Bearer secret")
        );
        assert!(config.root_api_key.is_none());
        assert!(config.account.is_none());
        assert!(config.user.is_none());
        assert!(!config.echo_command);

        let default_config =
            runtime_config(Some("secret".to_string()), None).expect("valid config");
        assert_eq!(default_config.url, OPENVIKING_COMPILE_URL);
        assert_eq!(default_config.timeout, 60.0);
    }

    #[test]
    fn runtime_config_sends_custom_headers_and_reserves_vault_auth() {
        let profile = serde_json::from_value(serde_json::json!({
            "extra_headers": {
                "X-Compile-Probe": "marker",
                "AUTHORIZATION": "Bearer from-file",
                "x-API-KEY": "from-file"
            }
        }))
        .unwrap();
        let config = runtime_config(Some("ARK_SECRET_PLACEHOLDER".to_string()), Some(profile))
            .expect("Vault placeholder should be accepted");
        let client = crate::base_client::BaseClient::new(
            &config.url,
            config.api_key.clone(),
            config.account.clone(),
            config.user.clone(),
            config.actor_peer_id.clone(),
            config.timeout,
            config.profile,
            config.extra_headers.clone(),
        );
        let headers = client.build_headers();
        assert_eq!(config.url, crate::config::DEFAULT_CUSTOM_URL);
        assert_eq!(headers.get("X-Compile-Probe").unwrap(), "marker");

        assert_eq!(
            headers
                .get(reqwest::header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok()),
            Some("Bearer ARK_SECRET_PLACEHOLDER")
        );
        assert!(!headers.contains_key("X-API-Key"));
    }

    #[test]
    fn runtime_config_requires_a_non_empty_api_key() {
        for value in [None, Some(String::new()), Some("  ".to_string())] {
            let error = runtime_config(value, None).expect_err("missing key must fail");
            assert!(error.to_string().contains(OPENVIKING_API_KEY_ENV));
        }
    }

    #[test]
    fn runtime_config_rejects_a_key_that_cannot_be_sent_as_an_http_header() {
        let error =
            runtime_config(Some("bad\nkey".to_string()), None).expect_err("invalid key must fail");
        assert!(error.to_string().contains(OPENVIKING_API_KEY_ENV));
    }
}
