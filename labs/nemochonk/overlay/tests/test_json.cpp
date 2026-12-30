#include <battlemage/json.h>

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

int main() {
    using battlemage::JsonValue;

    std::cout << "=== Test: JSON parser ===\n";

    // Scalar / container basics.
    {
        JsonValue v;
        std::string err;
        assert(JsonValue::parse(
            R"({"a": 1, "b": -2.5, "c": true, "d": false, "e": null, "f": "hi\n\u0041", "g": [1, 2, 3], "h": {"nested": 1e3}})",
            v, &err));
        assert(v.is_object());
        assert(v.find("a") != nullptr && v.find("a")->is_number() && v.find("a")->number == 1.0);
        assert(v.find("b") && v.find("b")->number == -2.5);
        assert(v.find("c") && v.find("c")->is_bool() && v.find("c")->boolean);
        assert(v.find("d") && v.find("d")->is_bool() && !v.find("d")->boolean);
        assert(v.find("e") && v.find("e")->is_null());
        assert(v.find("f") && v.find("f")->string == "hi\nA");
        assert(v.find("missing") == nullptr);
        assert(v.find("g") && v.find("g")->is_array() && v.find("g")->array.size() == 3);
        assert(v.find("g")->array[2].number == 3.0);
        const JsonValue* h = v.find("h");
        assert(h && h->is_object());
        assert(h->find("nested") && h->find("nested")->number == 1000.0);
        // find() on non-objects returns nullptr.
        assert(v.find("a")->find("x") == nullptr);
    }

    // String escapes and surrogate pairs.
    {
        JsonValue v;
        assert(JsonValue::parse(R"("\"\\\/\b\f\n\r\t")", v));
        assert(v.is_string());
        assert(v.string == "\"\\/\b\f\n\r\t");

        assert(JsonValue::parse(R"("\u00e9\u20ac")", v));
        assert(v.string == "\xC3\xA9\xE2\x82\xAC");

        assert(JsonValue::parse(R"("\uD83D\uDE00")", v));
        assert(v.string == "\xF0\x9F\x98\x80");
    }

    // Empty containers and whitespace.
    {
        JsonValue v;
        assert(JsonValue::parse(" { } ", v) && v.is_object() && v.object.empty());
        assert(JsonValue::parse(" [ ] ", v) && v.is_array() && v.array.empty());
        assert(JsonValue::parse("0", v) && v.number == 0.0);
        assert(JsonValue::parse("-0.25e2", v) && v.number == -25.0);
    }

    // Reject malformed input.
    {
        const char* bad[] = {
            "",
            "{\"a\":1,}",
            "{\"a\":1} trailing",
            "[1,2,]",
            "01",
            "-01",
            "1.",
            ".5",
            "1e",
            "1e+",
            "+1",
            "NaN",
            "Infinity",
            "\"unterminated",
            "\"bad\\xescape\"",
            "\"line\nbreak\"",
            "\"\\uD83D\"",
            "\"\\uDE00\"",
            "{\"a\" 1}",
            "{a:1}",
            "tru",
            "nul",
            "[",
            "{",
        };
        for (const char* s : bad) {
            JsonValue v;
            std::string err;
            const bool ok = JsonValue::parse(s, v, &err);
            if (ok) {
                std::cerr << "Should have failed: " << s << "\n";
                assert(false);
            }
            assert(!err.empty());
        }
        // Nesting limit.
        std::string deep;
        for (int i = 0; i < 300; ++i) deep.push_back('[');
        for (int i = 0; i < 300; ++i) deep.push_back(']');
        JsonValue v;
        assert(!JsonValue::parse(deep, v));
    }

    // Escape helper.
    assert(battlemage::json_escape("a\"b\\c\n\x01") == "a\\\"b\\\\c\\n\\u0001");

    std::cout << "JSON parser test passed.\n";
    return 0;
}
