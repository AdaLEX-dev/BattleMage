#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace battlemage {

// Minimal strict JSON DOM used for model configs, tokenizer metadata and manifests.
// Supports null/bool/number/string/array/object, full string escapes including
// UTF-16 surrogate pairs, and rejects trailing content / malformed numbers.
struct JsonValue {
    enum class Type {
        Null,
        Bool,
        Number,
        String,
        Array,
        Object,
    };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<JsonValue> array;
    std::map<std::string, JsonValue, std::less<>> object;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    // Object member lookup (nullptr when missing or not an object).
    const JsonValue* find(std::string_view key) const;
    bool contains(std::string_view key) const { return find(key) != nullptr; }

    // Strict parse: returns false and fills `error` (with byte offset) on failure.
    static bool parse(std::string_view text, JsonValue& out, std::string* error = nullptr);
};

std::string json_escape(std::string_view in);

} // namespace battlemage
