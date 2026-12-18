use rayon::prelude::*;
use similarity_core::{
    extract_functions, find_similar_functions_fast, find_similar_functions_in_file,
    FastSimilarityOptions, FunctionDefinition, SimilarityResult, TSEDOptions,
};
use std::fs;
use std::path::PathBuf;

/// File with its content and extracted functions
#[derive(Debug)]
pub struct FileData {
    pub path: PathBuf,
    pub content: String,
    pub functions: Vec<FunctionDefinition>,
}

/// Load and parse files in parallel
pub fn load_files_parallel(files: &[PathBuf]) -> Vec<FileData> {
    files
        .par_iter()
        .filter_map(|file| {
            match fs::read_to_string(file) {
                Ok(content) => {
                    let filename = file.to_string_lossy();
                    // Extract functions, skip if parse error
                    match extract_functions(&filename, &content) {
                        Ok(mut functions) => {
                            functions.retain(|function| !function.has_ignore_directive);
                            Some(FileData { path: file.clone(), content, functions })
                        }
                        Err(_) => None, // Skip files with parse errors
                    }
                }
                Err(e) => {
                    eprintln!("Error reading {}: {}", file.display(), e);
                    None
                }
            }
        })
        .collect()
}

/// Check for duplicates within files in parallel
pub fn check_within_file_duplicates_parallel(
    files: &[PathBuf],
    threshold: f64,
    options: &TSEDOptions,
    fast_mode: bool,
) -> Vec<(PathBuf, Vec<SimilarityResult>)> {
    files
        .par_iter()
        .filter_map(|file| match fs::read_to_string(file) {
            Ok(code) => {
                let file_str = file.to_string_lossy();

                let similar_pairs = if fast_mode {
                    let fast_options = FastSimilarityOptions {
                        fingerprint_threshold: 0.3,
                        similarity_threshold: threshold,
                        tsed_options: options.clone(),
                        debug_stats: false,
                    };
                    find_similar_functions_fast(&file_str, &code, &fast_options).ok()
                } else {
                    find_similar_functions_in_file(&file_str, &code, threshold, options).ok()
                };

                similar_pairs.and_then(|pairs| {
                    if pairs.is_empty() {
                        None
                    } else {
                        Some((file.clone(), pairs))
                    }
                })
            }
            Err(_) => None,
        })
        .collect()
}

/// Check for duplicates across files using parallel processing
pub fn check_cross_file_duplicates_parallel(
    file_data: &[FileData],
    threshold: f64,
    options: &TSEDOptions,
    _fast_mode: bool,
) -> Vec<(String, SimilarityResult, String)> {
    // Borrow functions by file index instead of copying each file's content per function,
    // and apply the same min_lines filter as the within-file check.
    let functions: Vec<(usize, &FunctionDefinition)> = file_data
        .iter()
        .enumerate()
        .flat_map(|(file_index, data)| data.functions.iter().map(move |func| (file_index, func)))
        .filter(|(_, func)| options.min_tokens.is_some() || func.line_count() >= options.min_lines)
        .collect();

    // Walk pairs lazily per outer index; materializing every O(n^2) pair exhausts memory.
    (0..functions.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let (file_index1, func1) = functions[i];
            let data1 = &file_data[file_index1];
            functions[i + 1..]
                .iter()
                .filter(move |(file_index2, _)| *file_index2 != file_index1)
                .filter_map(move |&(file_index2, func2)| {
                    let data2 = &file_data[file_index2];
                    match similarity_core::compare_functions(
                        func1,
                        func2,
                        &data1.content,
                        &data2.content,
                        options,
                    ) {
                        Ok(similarity) if similarity >= threshold => Some((
                            data1.path.to_string_lossy().to_string(),
                            SimilarityResult::new(func1.clone(), func2.clone(), similarity),
                            data2.path.to_string_lossy().to_string(),
                        )),
                        _ => None,
                    }
                })
        })
        .collect()
}
